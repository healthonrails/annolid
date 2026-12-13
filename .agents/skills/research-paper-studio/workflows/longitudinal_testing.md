# Longitudinal Across-Time Manuscript Testing & Regression Governance

Reusable workflow so research papers, evaluation suites, figures, and peer-review progress can be **deterministically tested across time** (across revisions, branches, future model updates, and multiple manuscripts in the same repository).

---

## 1. Why Test Papers Across Time?

Without automated longitudinal checks, manuscripts silently regress over weeks or months:
- A figure script re-run introduces banker's rounding drift (`22.95 -> 22.9`) or drops a label off the canvas.
- A quick prose edit introduces an unescaped `%`, a `>200`-word Abstract, a hype word, or a machine-local `/Users/...` link.
- The 2-column journal `.tex` gets updated while `arxiv/main.tex` or `arxiv/figures/*.pdf` goes stale.
- A subsequent revision inadvertently re-opens a P0 defect or degrades a benchmark metric without visibility.

Annolid prevents all four failure modes with a **three-layer across-time testing stack**.

---

## 2. Layer 1 — Versioned Quality Ledger (`paper/<slug>/paper_quality_history.json`)

Every paper directory maintains a compact, Git-tracked JSON ledger (`schema_version: 1`) containing:
1. **`review_rounds`:** Chronological list of structured multi-expert peer-review rounds (`round_id`, `date`, `git_rev`, `expert_count`, per-expert `scores`, `panel_mean`, `p0_open`, `p1_open`, `p2_open`, `decision`, `notes`).
2. **`snapshots`:** Chronological automated gate snapshots (`label`, `timestamp_utc`, `git_rev`, `title`, 8 boolean `gates`, and exact `metrics` counts).

### Recording Review Rounds & Snapshots
```bash
# Record a multi-expert peer-review round
.venv/bin/python scripts/paper_kit.py record-review paper/<slug> \
  --round-id round_3_signoff \
  --scores-json '{"expert1_neuro": 8.4, "expert2_cvpr": 7.3, "expert3_vos": 8.5, "expert4_geom": 8.5, "expert5_3d": 8.5, "expert6_biostat": 8.5, "expert7_visual": 8.3, "expert8_eic": 9.1}' \
  --decision "Accept" \
  --p0-open 0 --p1-open 0 --p2-open 0 \
  --notes "All Round-2 defects resolved; camera-ready polishes applied."

# Run all 8 gates, check for ANY regression vs previous snapshot/reviews, and record
.venv/bin/python scripts/paper_kit.py snapshot paper/<slug> \
  --label camera-ready-v1 \
  --require-ascii-primary \
  --record
```

### Automatic Across-Time Regression Assertions (`paper_kit.py snapshot`)
Every invocation of `snapshot` (with regression checking enabled by default) **fails with exit code 1** if:
- Any previously `PASS` gate regresses to `FAIL` (`audit_primary`, `audit_citations`, `audit_prose_math`, `audit_title_style`, `audit_arxiv`, `style_arxiv`, `edition_sync`, `audit_figures`).
- Any defect counter increases (`citation_errors`, `prose_errors`, `style_errors`, `unescaped_percents`, `tabular_mismatches`, `leak_hits`, `non_ascii_files`, `figure_errors`).
- Any new peer-review round lowers `panel_mean` or increases `p0_open` relative to the prior round.

---

## 3. Layer 2 — Deterministic Paper-Specific JSON→LaTeX Verifiers

For every paper backed by benchmark JSONs, create a lightweight verifier script (e.g., `scripts/verify_paper_numbers.py`) built directly on shared helpers imported from `scripts/paper_kit.py`:
- `round_half_up(value, ndigits)` / `round_half_up_no_lead_zero(value, ndigits)`
- `extract_table_rows(tex, label)` / `find_table_row(rows, needle, col=0)`
- `check_unescaped_percent(tex)` / `check_tabular_column_specs(tex)`

This guarantees that if a benchmark is re-run months later (e.g., with a newer model, new seed, or updated dataset), running the verifier immediately highlights every single table cell across BOTH journal and arXiv editions that drifted by even `0.1`!

---

## 4. Layer 3 — Continuous `pytest` Regression Tests (`tests/test_paper_kit.py`)

Lock every flagship paper into `tests/test_paper_kit.py` so every future PR / commit validates across time in `< 2 seconds`:
1. **Static + Style + Sync + Figure-SHA Gate:** Run `snapshot_manuscript_quality(Path("paper/<slug>"))` and assert `passed == True`, `regressions == []`, and `all_gates_passed == True`.
2. **Review Progression Integrity:** Load `paper/<slug>/paper_quality_history.json` and assert `evaluate_review_progression(history)["passed"] == True` (`p0_open == 0` on final round, monotonic `panel_mean` gain).
3. **Deterministic JSON→LaTeX Parity:** Invoke the paper's number verifier (`verify_paper_numbers.main() == 0`) inside pytest to guarantee zero numerical drift across future edits.
4. **Negative-Case Unit Coverage:** Test every detector (`audit_title_and_style`, `sync_journal_to_arxiv`, `audit_figures_print_scale`, `snapshot_manuscript_quality`, `evaluate_review_progression`) on synthetic failing fixtures so the guardrails themselves never silently rot.
