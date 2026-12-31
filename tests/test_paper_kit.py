"""Tests for scripts/paper_kit.py manuscript auditing and arXiv scaffolding."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tarfile

import pytest


def _load_paper_kit():
    spec = importlib.util.spec_from_file_location(
        "paper_kit", Path("scripts/paper_kit.py").resolve()
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_audit_manuscript_catches_abstract_cites_missing_bib_ascii_and_path_leaks(
    tmp_path: Path,
) -> None:
    pk = _load_paper_kit()
    bib = tmp_path / "references.bib"
    bib.write_text(
        "@article{ref_a, author={A}, title={T}, journal={J}, year={2026}}\n"
        "@article{ref_unused, author={B}, title={T2}, journal={J}, year={2026}}\n",
        encoding="utf-8",
    )
    bad_tex = tmp_path / "main.tex"
    bad_tex.write_text(
        "\\documentclass{article}\n"
        "\\begin{document}\n"
        "\\begin{abstract}\n"
        "Abstract with forbidden citation \\cite{ref_a} and em-dash \u2014 leak /Users/alice/foo.\n"
        "\\end{abstract}\n"
        "Body cites \\cite{ref_a,ref_missing}.\n"
        "\\bibliography{references}\n"
        "\\end{document}\n",
        encoding="utf-8",
    )

    rep = pk.audit_manuscript(bad_tex, max_abstract_words=200, require_ascii=True)
    assert not rep["passed"]
    assert rep["abstract_citations"] == 1
    assert rep["bib_missing"] == ["ref_missing"]
    assert rep["bib_uncited"] == ["ref_unused"]
    assert "main.tex" in rep["non_ascii_files"]
    assert len(rep["local_path_leaks"]) == 1


def test_audit_manuscript_passes_clean_arxiv_source_and_init_scaffold(
    tmp_path: Path,
) -> None:
    pk = _load_paper_kit()
    # 1. Scaffold a brand-new arXiv project from shared template
    figs = tmp_path / "src_figs"
    figs.mkdir()
    (figs / "fig1.pdf").write_bytes(b"%PDF-1.4\n%%EOF\n")
    (figs / "fig1.png").write_bytes(b"\x89PNG\r\n\x1a\n")

    out_dir = tmp_path / "new_arxiv"
    res = pk.init_arxiv_scaffold(
        out_dir,
        title="Test Paper Title",
        subtitle="A Clean Subtitle",
        author="Chen Yang",
        affiliation="Dept. of Psychology, Cornell University, Ithaca, NY 14853",
        email="{cy384}@cornell.edu",
        figures_dir=figs,
    )
    assert (out_dir / "arxiv.sty").is_file()
    assert (out_dir / "main.tex").is_file()
    assert (out_dir / "figures" / "fig1.pdf").is_file()
    assert not (out_dir / "figures" / "fig1.png").exists()
    assert res["copied_figures"] == ["figures/fig1.pdf"]

    tex_text = (out_dir / "main.tex").read_text(encoding="utf-8")
    assert tex_text.startswith("\\pdfoutput=1")
    assert "cy384@cornell.edu" in tex_text
    assert "{cy384}" not in tex_text
    assert "\\date{}" in tex_text
    assert "\\date{\\today}" not in tex_text

    # 2. Verify live manuscript in repo passes static audit cleanly
    repo_arxiv = Path("paper/beyond_point_clicking/arxiv/main.tex")
    rep = pk.audit_manuscript(repo_arxiv, max_abstract_words=200, require_ascii=True)
    assert rep["passed"], f"Unexpected audit failures: {rep['failures']}"
    assert rep["has_pdfoutput_1"] is True
    assert rep["bib_cited_count"] == 35
    assert rep["bib_defined_count"] == 35
    assert rep["abstract_citations"] == 0
    assert rep["non_ascii_files"] == {}
    assert rep["local_path_leaks"] == []


def test_workspace_research_paper_studio_skill_and_template_present() -> None:
    skill_dir = Path(".agents/skills/research-paper-studio")
    skill_md = skill_dir / "SKILL.md"
    arxiv_sty = skill_dir / "templates/arxiv.sty"
    assert skill_md.is_file()
    assert arxiv_sty.is_file()
    text = skill_md.read_text(encoding="utf-8")
    assert "name: research-paper-studio" in text
    assert "paper_kit.py" in text
    for subcmd in (
        "audit-prose-math",
        "audit-title-style",
        "sync-arxiv",
        "audit-figures",
        "snapshot",
        "record-review",
    ):
        assert subcmd in text
    for wf in (
        "workflows/innovation_and_title.md",
        "workflows/writing_style_and_rigor.md",
        "workflows/peer_review_and_revision.md",
        "workflows/longitudinal_testing.md",
    ):
        wf_path = skill_dir / wf
        assert wf_path.is_file(), f"Missing reusable workflow playbook: {wf_path}"
        assert wf in text
    sty_text = arxiv_sty.read_text(encoding="utf-8")
    for env in (
        "theorem",
        "proposition",
        "lemma",
        "corollary",
        "definition",
        "remark",
    ):
        assert f"\\newtheorem{{{env}}}" in sty_text


def test_audit_citations_catches_fake_techreport_wrong_annolid_author_and_initial_only(
    tmp_path: Path,
) -> None:
    pk = _load_paper_kit()
    bad_bib = tmp_path / "bad.bib"
    bad_bib.write_text(
        "@misc{yang2024annolid,\n"
        "  author = {Yang, Chen and Garcia, J. C. G. and Cleland, Thomas A.},\n"
        "  title = {{Annolid}: package},\n"
        "  year = {2024--2026}\n"
        "}\n"
        "@techreport{annolid2026fastpose,\n"
        "  author = {{Annolid Team}},\n"
        "  title = {FastPose},\n"
        "  institution = {Annolid Technical Report},\n"
        "  note = {\\texttt{paper/annolid\\_fastpose/}},\n"
        "  year = {2026}\n"
        "}\n"
        "@article{abbrev2025,\n"
        "  author = {Pu, X. and Sajjadi, M. S.},\n"
        "  title = {Short Initials Example},\n"
        "  journal = {arXiv},\n"
        "  year = {2025}\n"
        "}\n",
        encoding="utf-8",
    )
    rep = pk.audit_citations(bad_bib)
    assert not rep["passed"]
    assert (
        rep["error_count"] == 3
    )  # wrong Annolid author + year range + repo techreport
    assert rep["warning_count"] == 1  # initial-only authors
    flags_by_key = {e["key"]: e["flags"] for e in rep["entries"]}
    assert "unverified_annolid_author" in flags_by_key["yang2024annolid"]
    assert "year_range" in flags_by_key["yang2024annolid"]
    assert "internal_repo_techreport" in flags_by_key["annolid2026fastpose"]
    assert "initial_only_authors" in flags_by_key["abbrev2025"]

    # Verified repository references.bib must pass with 0 errors and 0 warnings
    good_rep = pk.audit_citations(
        Path("paper/beyond_point_clicking/arxiv/references.bib")
    )
    assert good_rep["passed"], f"Errors: {good_rep['errors']}"
    assert good_rep["entry_count"] == 35
    assert good_rep["warning_count"] == 0


def test_check_editions_sync_passes_on_repo_dual_edition_manuscript(
    tmp_path: Path,
) -> None:
    pk = _load_paper_kit()
    rep = pk.check_editions_sync(
        Path("paper/beyond_point_clicking/beyond_point_clicking.tex"),
        Path("paper/beyond_point_clicking/arxiv/main.tex"),
    )
    assert rep["passed"], f"Sync mismatches: {rep['mismatches']}"
    assert rep["cited_count_a"] == 35
    assert rep["cited_count_b"] == 35
    assert rep["defined_count_a"] == 35
    assert rep["defined_count_b"] == 35
    assert rep["eq_label_count_a"] == 8
    assert rep["eq_label_count_b"] == 8
    assert rep["theorem_like_counts_a"] == {"proposition": 3}
    assert rep["theorem_like_counts_b"] == {"proposition": 3}
    assert rep["proof_count_a"] == 3
    assert rep["proof_count_b"] == 3

    # Verify check_editions_sync catches proof/equation drift between editions
    tex_a = tmp_path / "a.tex"
    tex_b = tmp_path / "b.tex"
    tex_a.write_text(
        "\\begin{document}\n\\begin{abstract}Short abstract.\\end{abstract}\n"
        "\\begin{proposition}Claim.\\begin{equation}x=1\\label{eq:one}\\end{equation}\\end{proposition}\n"
        "\\begin{proof}By~\\eqref{eq:one}.\\end{proof}\n\\end{document}\n",
        encoding="utf-8",
    )
    tex_b.write_text(
        "\\begin{document}\n\\begin{abstract}Short abstract.\\end{abstract}\n"
        "\\begin{proposition}Claim.\\begin{equation}x=1\\label{eq:two}\\end{equation}\\end{proposition}\n"
        "\\end{document}\n",
        encoding="utf-8",
    )
    drift = pk.check_editions_sync(tex_a, tex_b)
    assert not drift["passed"]
    assert any("Equation label mismatch" in m for m in drift["mismatches"])
    assert any("Proof count mismatch" in m for m in drift["mismatches"])


def test_audit_prose_and_math_catches_defects_and_passes_repo_editions(
    tmp_path: Path,
) -> None:
    pk = _load_paper_kit()
    bad_tex = tmp_path / "draft.tex"
    bad_tex.write_text(
        "\\documentclass{article}\n"
        "\\begin{document}\n"
        "This groundbreaking method crushes baselines! It works BOTH fast AND accurately.\n"
        "Legitimate LaTeX syntax should pass: \\resizebox{\\textwidth}{!}{x} "
        "\\textcolor{blue!60}{VLM} on MARS and $n! = \\Gamma(n+1)$.\n"
        "\\begin{proposition}\\label{prop:dup}\n"
        "Statement using missing ref \\eqref{eq:missing}.\n"
        "\\begin{equation}a = b\\label{eq:unused}\\end{equation}\n"
        "\\end{proposition}\n"
        "\\section{Dup}\\label{prop:dup}\n"
        "\\end{document}\n",
        encoding="utf-8",
    )

    soft = pk.audit_prose_and_math(bad_tex)
    assert not soft["passed"]
    assert len(soft["exclamations"]) == 1
    assert [(x["word"]) for x in soft["shouting_caps"]] == ["BOTH", "AND"]
    assert len(soft["hype_terms"]) == 2
    assert soft["duplicate_labels"] == ["prop:dup"]
    assert soft["undefined_refs"] == ["eq:missing"]
    assert "eq:unused" in soft["unreferenced_math_thm_labels"]
    assert soft["theorem_like_total"] == 1
    assert soft["proof_count"] == 0
    assert soft["warning_count"] == 3  # unproved + unreferenced + hype

    strict = pk.audit_prose_and_math(bad_tex, require_proofs=True, strict_tone=True)
    assert not strict["passed"]
    assert strict["error_count"] == soft["error_count"] + 2  # unproved + hype

    # Both synchronized repository editions must pass with 0 errors and 0 warnings
    for repo_tex in (
        Path("paper/beyond_point_clicking/arxiv/main.tex"),
        Path("paper/beyond_point_clicking/beyond_point_clicking.tex"),
    ):
        clean = pk.audit_prose_and_math(repo_tex, require_proofs=True, strict_tone=True)
        assert clean["passed"], f"{repo_tex}: errors={clean['errors']}"
        assert clean["warning_count"] == 0, f"{repo_tex}: warnings={clean['warnings']}"
        assert clean["theorem_like_total"] == 3
        assert clean["proof_count"] == 3
        assert len(clean["exclamations"]) == 0
        assert len(clean["shouting_caps"]) == 0
        assert len(clean["hype_terms"]) == 0


def test_round_half_up_and_table_parsing_helpers() -> None:
    pk = _load_paper_kit()
    # Critical .5 ties that drift under Python's banker's rounding
    assert pk.round_half_up(22.95, 1) == "23.0"
    assert pk.round_half_up(31.65, 1) == "31.7"
    assert pk.round_half_up(81.55, 1) == "81.6"
    assert pk.round_half_up(0.8755, 3) == "0.876"
    assert pk.round_half_up_no_lead_zero(0.3214, 3) == ".321"
    assert pk.round_half_up_signed(-0.00225, 4) == "-0.0023"
    assert pk.round_half_up_signed(0.04785, 4) == "+0.0479"
    assert pk.round_half_up_signed(-0.5, 1, unicode_minus=True) == "\u22120.5"
    assert (
        pk.strip_tex_cell(r"$\mathbf{0.1} \to 0.2\times 10^{-3}$")
        == r"0.1 \to 0.2x 10^{-3}"
    )
    assert (
        pk.strip_tex_cell(
            r"$\mathbf{0.1} \to 0.2\times 10^{-3}$", normalize_arrows=True
        )
        == "0.1 -> 0.2x 10^{-3}"
    )
    cell_errs: list[str] = []
    pk.expect_cell_token(r"\textbf{+0.4227} (0.0082)", "+0.4227", "ok_cell", cell_errs)
    pk.expect_cell_token(r"\textbf{+0.4227}", "+0.9999", "bad_cell", cell_errs)
    assert len(cell_errs) == 1 and "bad_cell" in cell_errs[0]
    ci_errs: list[str] = []
    pk.check_no_inverted_cis(
        {"a_ci95": [1.0, 2.0], "nested": [{"b_ci95": [5.0, 4.0]}]}, "root", ci_errs
    )
    assert len(ci_errs) == 1 and "b_ci95" in ci_errs[0]

    sample_tex = (
        "\\begin{table}[t]\n"
        "\\label{tab:demo}\n"
        "\\begin{tabular}{@{}lcc@{}}\n"
        "\\toprule\n"
        "\\textbf{Model} & \\textbf{A} & \\textbf{B} \\\\\n"
        "\\midrule\n"
        "\\multicolumn{3}{@{}l}{\\emph{Block}} \\\\\n"
        "\\texttt{Ours} & \\textbf{77.4 $\\pm$ 0.1} & 0.514 \\\\\n"
        "BadRow & 1.0 & 2.0 & 3.0 \\\\\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table}\n"
    )
    rows = pk.extract_table_rows(sample_tex, "tab:demo")
    ours = pk.find_table_row(rows, "Ours")
    assert ours == ["Ours", "77.4 +/- 0.1", "0.514"]

    mismatches = pk.check_tabular_column_specs(sample_tex)
    assert len(mismatches) == 1
    assert mismatches[0]["declared_cols"] == 3
    assert mismatches[0]["row_cols"] == 4


def test_audit_title_and_style_catches_defects_and_preserves_adjacent_macros(
    tmp_path: Path,
) -> None:
    pk = _load_paper_kit()
    bad_tex = tmp_path / "demo.tex"
    bad_tex.write_text(
        "\\documentclass{article}\n"
        "\\title{\\vspace{-1em}\\Large\\textbf{A Novel Revolutionary Method}}\n"
        "\\author{%\n"
        "  Chen Yang\\\n"
        "  Cornell University\n"
        "}\n"
        "\\date{\\today}\n"
        "\\begin{document}\n"
        "\\maketitle\n"
        "Accuracy reached 85% with TODO placeholder.\n"
        "\\begin{tabular}{@{}lc@{}}\n"
        "A & B & C \\\\\n"
        "\\end{tabular}\n"
        "\\end{document}\n",
        encoding="utf-8",
    )
    bad_md = tmp_path / "demo.md"
    bad_md.write_text(
        "See [paper](file:///Users/alice/paper.tex) and SuperMouse baseline.\n",
        encoding="utf-8",
    )

    rep = pk.audit_title_and_style(
        bad_tex,
        strict_title=True,
        forbid_today=True,
        require_governance=True,
        forbidden_terms=["SuperMouse"],
    )
    assert not rep["passed"]
    # Adjacent \Large\textbf{A ...} must NOT eat the first word "A"
    assert rep["title"] == "A Novel Revolutionary Method"
    assert rep["title_word_count"] == 4
    assert [t.lower() for t in rep["title_hype_terms"]] == ["novel", "revolutionary"]
    assert rep["single_backslash_author"] is True
    assert rep["uses_date_today"] is True
    assert len(rep["unescaped_percents"]) == 1
    assert len(rep["tabular_mismatches"]) == 1
    assert len(rep["missing_governance"]) == 5
    tokens = {h["token"] for h in rep["leak_hits"]}
    assert {"TODO", "file:///Users/", "SuperMouse"} <= tokens


def _write_valid_pdf(path: Path, text: str = "Axis 8pt", fontsize: float = 8.0) -> None:
    """Create a tiny valid 1-page vector PDF (7.2x3.5 in) for figure audit tests."""
    try:
        import pymupdf  # type: ignore[import-not-found]

        doc = pymupdf.open()
        page = doc.new_page(width=7.2 * 72.0, height=3.5 * 72.0)
        page.insert_text((36, 72), text, fontsize=fontsize)
        doc.save(path)
        doc.close()
        return
    except Exception:
        # Pure-stdlib minimal valid 1-page empty PDF fallback when PyMuPDF is absent.
        # Embed a comment carrying `text` so distinct fixtures have distinct SHA-256 hashes.
        safe_comment = (
            text.replace("\r", " ").replace("\n", " ").encode("ascii", "ignore")
        )
        path.write_bytes(
            b"%PDF-1.4\n"
            b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
            b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n"
            b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 518 252] >> endobj\n"
            b"xref\n0 4\n0000000000 65535 f \n0000000009 00000 n \n"
            b"0000000058 00000 n \n0000000115 00000 n \n"
            b"trailer << /Size 4 /Root 1 0 R >>\nstartxref\n190\n% "
            + safe_comment
            + b"\n%%EOF\n"
        )


def test_sync_journal_to_arxiv_and_audit_figures(tmp_path: Path) -> None:
    pk = _load_paper_kit()
    paper_dir = tmp_path / "my_paper"
    arxiv_dir = paper_dir / "arxiv"
    figs_dir = paper_dir / "figures"
    figs_dir.mkdir(parents=True)
    arxiv_dir.mkdir(parents=True)

    _write_valid_pdf(figs_dir / "fig1.pdf", text="Label A", fontsize=8.0)
    (paper_dir / "references.bib").write_text(
        "@article{smith2025demo,\n"
        "  author = {Smith, Jane},\n"
        "  title = {Structured Demo},\n"
        "  journal = {Journal of Demos},\n"
        "  year = {2025}\n"
        "}\n",
        encoding="utf-8",
    )
    journal_tex = paper_dir / "my_paper.tex"
    journal_tex.write_text(
        "\\documentclass[10pt,twocolumn]{article}\n"
        "\\hypersetup{pdftitle={Structured Demo Paper}, pdfauthor={Jane Smith}}\n"
        "\\title{\\Large\\textbf{Structured Demo Paper for Multi-Lab Tracking}}\n"
        "\\author{Jane Smith}\n"
        "\\date{}\n"
        "\\begin{document}\n"
        "\\maketitle\n"
        "\\begin{abstract}\n"
        "\\vspace{-0.4em}\n"
        "A concise citation-free abstract.\n"
        "\\end{abstract}\n"
        "\\section{Introduction}\n"
        "Prior work~\\cite{smith2025demo} shows gains.\n"
        "\\begin{figure*}[t]\\includegraphics[width=0.96\\textwidth]{figures/fig1.pdf}\\end{figure*}\n"
        "\\begin{table*}[t]\\begin{tabular}{@{}lc@{}}A & 1 \\\\\\end{tabular}\\end{table*}\n"
        "\\bibliography{references}\n"
        "\\end{document}\n",
        encoding="utf-8",
    )
    arxiv_tex = arxiv_dir / "main.tex"
    arxiv_tex.write_text(
        "\\pdfoutput=1\n"
        "\\documentclass[10pt]{article}\n"
        "\\hypersetup{pdftitle={Structured Demo Paper}, pdfauthor={Jane Smith}}\n"
        "\\title{Structured Demo Paper for Multi-Lab Tracking}\n"
        "\\author{Jane Smith}\n"
        "\\date{\\today}\n"
        "\\begin{document}\n"
        "\\maketitle\n"
        "\\end{document}\n",
        encoding="utf-8",
    )

    sync_res = pk.sync_journal_to_arxiv(journal_tex, arxiv_tex)
    assert sync_res["passed"], f"Sync failed: {sync_res['sync_report']['mismatches']}"
    assert sync_res["copied_bib"] == "references.bib"
    assert sync_res["copied_figures"] == ["fig1.pdf"]
    synced_txt = arxiv_tex.read_text(encoding="utf-8")
    assert "\\date{}" in synced_txt
    assert "\\begin{figure}[tbp]" in synced_txt
    assert "\\begin{table}[tbp]" in synced_txt
    assert "\\textwidth" not in synced_txt

    fig_ok = pk.audit_figures_print_scale(
        figs_dir, arxiv_figures_dir=arxiv_dir / "figures"
    )
    assert fig_ok["passed"], f"Unexpected figure errors: {fig_ok['errors']}"

    # Corrupt arxiv figure -> audit_figures_print_scale must detect SHA mismatch
    _write_valid_pdf(arxiv_dir / "figures" / "fig1.pdf", text="Stale", fontsize=8.0)
    fig_bad = pk.audit_figures_print_scale(
        figs_dir, arxiv_figures_dir=arxiv_dir / "figures"
    )
    assert not fig_bad["passed"]
    assert any("SHA-256 mismatch" in e for e in fig_bad["errors"])


def test_longitudinal_review_and_snapshot_regression_detection(tmp_path: Path) -> None:
    pk = _load_paper_kit()
    paper_dir = tmp_path / "long_paper"
    arxiv_dir = paper_dir / "arxiv"
    figs_dir = paper_dir / "figures"
    figs_dir.mkdir(parents=True)
    arxiv_dir.mkdir(parents=True)
    _write_valid_pdf(figs_dir / "fig1.pdf", text="Clean", fontsize=8.0)
    (paper_dir / "references.bib").write_text(
        "@article{doe2025test,\n"
        "  author = {Doe, Alex},\n"
        "  title = {Longitudinal Benchmark},\n"
        "  journal = {Nature Methods},\n"
        "  year = {2025}\n"
        "}\n",
        encoding="utf-8",
    )
    clean_journal = paper_dir / "long_paper.tex"
    clean_journal.write_text(
        "\\documentclass[10pt,twocolumn]{article}\n"
        "\\hypersetup{pdftitle={Longitudinal Benchmark Study}, pdfauthor={Alex Doe}}\n"
        "\\title{Longitudinal Benchmark Study for Animal Tracking}\n"
        "\\author{Alex Doe}\n"
        "\\date{}\n"
        "\\begin{document}\n"
        "\\maketitle\n"
        "\\begin{abstract}\n"
        "Concise summary of benchmark findings across three laboratories.\n"
        "\\end{abstract}\n"
        "\\section{Introduction}\n"
        "We extend prior work~\\cite{doe2025test} with 95\\% recall.\n"
        "\\section{Discussion}\n"
        "\\paragraph{Code Availability.} Repo.\n"
        "\\paragraph{Data Availability.} Public.\n"
        "\\paragraph{Animal Ethics.} None.\n"
        "\\paragraph{Funding and Competing Interests.} None.\n"
        "\\bibliography{references}\n"
        "\\end{document}\n",
        encoding="utf-8",
    )
    arxiv_tex = arxiv_dir / "main.tex"
    arxiv_tex.write_text(
        "\\pdfoutput=1\n"
        "\\documentclass[10pt]{article}\n"
        "\\hypersetup{pdftitle={Longitudinal Benchmark Study}, pdfauthor={Alex Doe}}\n"
        "\\title{Longitudinal Benchmark Study for Animal Tracking}\n"
        "\\author{Alex Doe}\n"
        "\\date{}\n"
        "\\begin{document}\n"
        "\\maketitle\n"
        "\\end{document}\n",
        encoding="utf-8",
    )
    assert pk.sync_journal_to_arxiv(clean_journal, arxiv_tex)["passed"]

    # Record improving review rounds + clean baseline snapshot
    r1 = pk.record_review_round(
        paper_dir,
        round_id="r1",
        scores={"e1": 5.5, "e2": 6.0},
        decision="Major Revision",
        p0_open=3,
        date_str="2026-12-01",
    )
    assert r1["progression"]["passed"]
    r2 = pk.record_review_round(
        paper_dir,
        round_id="r2",
        scores={"e1": 8.5, "e2": 8.7},
        decision="Accept",
        p0_open=0,
        date_str="2026-12-10",
    )
    assert r2["progression"]["passed"]
    assert r2["progression"]["total_gain"] == 2.85

    s1 = pk.snapshot_manuscript_quality(
        paper_dir, label="v1", record=True, require_ascii_primary=True
    )
    assert s1["passed"], f"Baseline snapshot failed: {s1}"

    # Introduce a regression (unescaped % in journal tex) -> snapshot MUST fail with regression
    clean_journal.write_text(
        clean_journal.read_text(encoding="utf-8").replace("95\\%", "95%"),
        encoding="utf-8",
    )
    s2 = pk.snapshot_manuscript_quality(
        paper_dir, label="v2-bad", record=False, require_ascii_primary=True
    )
    assert not s2["passed"]
    assert any("audit_title_style" in reg for reg in s2["regressions"])
    assert any("unescaped_percents" in reg for reg in s2["regressions"])

    # Introduce a review score regression -> progression MUST fail
    r3_bad = pk.record_review_round(
        paper_dir,
        round_id="r3_regressed",
        scores={"e1": 7.0, "e2": 7.0},
        decision="Major Revision",
        p0_open=1,
        date_str="2026-12-12",
    )
    assert not r3_bad["progression"]["passed"]
    assert len(r3_bad["progression"]["regressions"]) == 2


def test_live_repo_papers_longitudinal_and_number_verification() -> None:
    """Across-time regression guard for flagship manuscripts in paper/."""
    pk = _load_paper_kit()

    # 1. Parts Before Points: all 8 gates, longitudinal quality history, & JSON number parity
    p2p_snap = pk.snapshot_manuscript_quality(
        Path("paper/parts_before_points"),
        require_ascii_primary=True,
        strict_tone=True,
        forbid_today=True,
        forbidden_terms=["SuperMouse"],
    )
    assert p2p_snap["passed"], (
        f"parts_before_points snapshot failed: gates={p2p_snap['snapshot']['gates']} "
        f"regressions={p2p_snap['regressions']}"
    )
    assert p2p_snap["review_progression"]["round_count"] >= 3
    assert p2p_snap["review_progression"]["latest_mean"] >= 8.0

    # Verify Parts Before Points cross-surface title parity & strict narrative readability
    p2p_parity = pk.check_title_parity(Path("paper/parts_before_points"))
    assert p2p_parity["passed"], f"Title parity failed: {p2p_parity['mismatches']}"
    p2p_read = pk.audit_readability(
        Path("paper/parts_before_points/parts_before_points.tex"), strict=True
    )
    assert p2p_read["passed"], f"Readability failed: {p2p_read['errors']}"

    # Run deterministic JSON -> LaTeX table verifier for Parts Before Points
    v_spec = importlib.util.spec_from_file_location(
        "verify_paper_numbers", Path("scripts/verify_paper_numbers.py").resolve()
    )
    assert v_spec is not None and v_spec.loader is not None
    v_mod = importlib.util.module_from_spec(v_spec)
    v_spec.loader.exec_module(v_mod)
    assert v_mod.main() == 0

    # 2. Beyond Point Clicking: all 8 gates remain regression-free
    bpc_snap = pk.snapshot_manuscript_quality(
        Path("paper/beyond_point_clicking"),
        require_proofs=True,
        strict_tone=True,
        forbid_today=False,
    )
    assert bpc_snap["passed"], (
        f"beyond_point_clicking snapshot failed: gates={bpc_snap['snapshot']['gates']} "
        f"regressions={bpc_snap['regressions']}"
    )

    # 3. From Poses to Circuits: all 8 gates, 4-round longitudinal quality history,
    #    strict readability, title parity, and column-indexed JSON number verifier
    ptc_snap = pk.snapshot_manuscript_quality(
        Path("paper/pixels_to_circuits"),
        require_ascii_primary=True,
        require_proofs=True,
        strict_tone=True,
        forbid_today=True,
    )
    assert ptc_snap["passed"], (
        f"pixels_to_circuits snapshot failed: gates={ptc_snap['snapshot']['gates']} "
        f"regressions={ptc_snap['regressions']}"
    )
    assert ptc_snap["review_progression"]["round_count"] >= 4
    assert ptc_snap["review_progression"]["latest_mean"] >= 9.0
    ptc_parity = pk.check_title_parity(Path("paper/pixels_to_circuits"))
    assert ptc_parity["passed"], (
        f"pixels_to_circuits title parity failed: {ptc_parity['mismatches']}"
    )
    ptc_read = pk.audit_readability(
        Path("paper/pixels_to_circuits/pixels_to_circuits.tex"), strict=True
    )
    assert ptc_read["passed"], (
        f"pixels_to_circuits readability failed: {ptc_read['errors']}"
    )
    v_ptc_spec = importlib.util.spec_from_file_location(
        "verify_pixels_to_circuits_numbers",
        Path("scripts/verify_pixels_to_circuits_numbers.py").resolve(),
    )
    assert v_ptc_spec is not None and v_ptc_spec.loader is not None
    v_ptc_mod = importlib.util.module_from_spec(v_ptc_spec)
    v_ptc_spec.loader.exec_module(v_ptc_mod)
    assert v_ptc_mod.main() == 0

    # 4. FastPose: all 8 gates, 4-round longitudinal quality history,
    #    strict readability, title parity, JSON/LaTeX verifier, and clean-room arXiv tarball
    fp_dir = Path("paper/annolid_fastpose")
    fp_snap = pk.snapshot_manuscript_quality(
        fp_dir,
        require_ascii_primary=True,
        require_proofs=True,
        strict_tone=True,
        forbid_today=True,
    )
    assert fp_snap["passed"], (
        f"annolid_fastpose snapshot failed: gates={fp_snap['snapshot']['gates']} "
        f"regressions={fp_snap['regressions']}"
    )
    assert fp_snap["review_progression"]["round_count"] >= 4
    assert fp_snap["review_progression"]["latest_mean"] >= 9.0
    assert fp_snap["review_progression"]["regressions"] == []
    fp_hist = json.loads(
        (fp_dir / "paper_quality_history.json").read_text(encoding="utf-8")
    )
    latest_round = fp_hist["review_rounds"][-1]
    assert latest_round["p0_open"] == 0
    assert latest_round["p1_open"] == 0
    assert latest_round["decision"] == "Strong Recommend to Publish"
    fp_parity = pk.check_title_parity(fp_dir)
    assert fp_parity["passed"], (
        f"annolid_fastpose title parity failed: {fp_parity['mismatches']}"
    )
    fp_read = pk.audit_readability(fp_dir / "annolid_fastpose.tex", strict=True)
    assert fp_read["passed"], (
        f"annolid_fastpose readability failed: {fp_read['errors']}"
    )
    v_fp_spec = importlib.util.spec_from_file_location(
        "verify_fastpose_paper_numbers",
        Path("scripts/verify_fastpose_paper_numbers.py").resolve(),
    )
    assert v_fp_spec is not None and v_fp_spec.loader is not None
    v_fp_mod = importlib.util.module_from_spec(v_fp_spec)
    v_fp_spec.loader.exec_module(v_fp_mod)
    assert v_fp_mod.main() == 0

    fp_tar = fp_dir / "arxiv_submission_annolid_fastpose.tar.gz"
    assert fp_tar.is_file()
    with tarfile.open(fp_tar, "r:gz") as tf:
        names = set(tf.getnames())
        assert {"main.tex", "arxiv.sty", "references.bib", "main.bbl"} <= names
        assert (
            sum(1 for n in names if n.startswith("figures/") and n.endswith(".pdf"))
            == 7
        )
        assert not any(
            n.endswith((".aux", ".log", ".out", ".blg", ".png")) for n in names
        )
        for member in tf.getmembers():
            if member.isfile() and member.name.endswith(
                (".tex", ".sty", ".bib", ".bbl")
            ):
                extracted = tf.extractfile(member)
                assert extracted is not None
                body = extracted.read().decode("utf-8", errors="ignore")
                assert "/Users/" not in body, f"Local path leak in {member.name}"

    # 5. MorphAtlas: all 8 gates, 3-round unanimous-accept longitudinal quality history,
    #    strict readability, title parity, Tables 1-8 JSON/LaTeX verifier, & arXiv tarball
    ma_dir = Path("paper/morphatlas")
    ma_snap = pk.snapshot_manuscript_quality(
        ma_dir,
        require_ascii_primary=True,
        require_proofs=True,
        strict_tone=True,
        forbid_today=True,
    )
    assert ma_snap["passed"], (
        f"morphatlas snapshot failed: gates={ma_snap['snapshot']['gates']} "
        f"regressions={ma_snap['regressions']}"
    )
    assert ma_snap["review_progression"]["round_count"] >= 3
    assert ma_snap["review_progression"]["latest_mean"] >= 9.0
    assert ma_snap["review_progression"]["regressions"] == []
    ma_hist = json.loads(
        (ma_dir / "paper_quality_history.json").read_text(encoding="utf-8")
    )
    ma_latest_round = ma_hist["review_rounds"][-1]
    assert ma_latest_round["p0_open"] == 0
    assert ma_latest_round["p1_open"] == 0
    assert "Strong Recommend" in ma_latest_round["decision"]
    ma_parity = pk.check_title_parity(ma_dir)
    assert ma_parity["passed"], (
        f"morphatlas title parity failed: {ma_parity['mismatches']}"
    )
    ma_read = pk.audit_readability(ma_dir / "morphatlas.tex", strict=True)
    assert ma_read["passed"], f"morphatlas readability failed: {ma_read['errors']}"
    v_ma_spec = importlib.util.spec_from_file_location(
        "verify_morphatlas_paper_numbers",
        Path("scripts/verify_morphatlas_paper_numbers.py").resolve(),
    )
    assert v_ma_spec is not None and v_ma_spec.loader is not None
    v_ma_mod = importlib.util.module_from_spec(v_ma_spec)
    v_ma_spec.loader.exec_module(v_ma_mod)
    assert v_ma_mod.main() == 0

    ma_tar = ma_dir / "arxiv_submission_morphatlas.tar.gz"
    assert ma_tar.is_file()
    assert ma_tar.stat().st_size <= 6 * 1024 * 1024
    with tarfile.open(ma_tar, "r:gz") as tf:
        ma_names = set(tf.getnames())
        assert {"main.tex", "arxiv.sty", "references.bib", "main.bbl"} <= ma_names
        assert (
            sum(1 for n in ma_names if n.startswith("figures/") and n.endswith(".pdf"))
            == 6
        )
        assert not any(
            n.endswith((".aux", ".log", ".out", ".blg", ".png")) for n in ma_names
        )
        for member in tf.getmembers():
            if member.isfile() and member.name.endswith(
                (".tex", ".sty", ".bib", ".bbl")
            ):
                extracted = tf.extractfile(member)
                assert extracted is not None
                body = extracted.read().decode("utf-8", errors="ignore")
                assert "/Users/" not in body, f"Local path leak in {member.name}"

    # 6. Sign Before Fit: all 8 gates, 3-round unanimous-accept longitudinal quality history,
    #    strict readability, title parity, Tables 1-6 JSON/LaTeX verifier, & arXiv tarball
    sbf_dir = Path("paper/sign_before_fit")
    sbf_snap = pk.snapshot_manuscript_quality(
        sbf_dir,
        require_ascii_primary=True,
        require_proofs=True,
        strict_tone=True,
        forbid_today=True,
    )
    assert sbf_snap["passed"], (
        f"sign_before_fit snapshot failed: gates={sbf_snap['snapshot']['gates']} "
        f"regressions={sbf_snap['regressions']}"
    )
    assert sbf_snap["review_progression"]["round_count"] >= 3
    assert sbf_snap["review_progression"]["latest_mean"] >= 9.0
    assert sbf_snap["review_progression"]["regressions"] == []
    sbf_hist = json.loads(
        (sbf_dir / "paper_quality_history.json").read_text(encoding="utf-8")
    )
    sbf_latest_round = sbf_hist["review_rounds"][-1]
    assert sbf_latest_round["p0_open"] == 0
    assert sbf_latest_round["p1_open"] == 0
    assert "Strong Recommend" in sbf_latest_round["decision"]
    sbf_parity = pk.check_title_parity(sbf_dir)
    assert sbf_parity["passed"], (
        f"sign_before_fit title parity failed: {sbf_parity['mismatches']}"
    )
    sbf_read = pk.audit_readability(sbf_dir / "sign_before_fit.tex", strict=True)
    assert sbf_read["passed"], (
        f"sign_before_fit readability failed: {sbf_read['errors']}"
    )
    v_sbf_spec = importlib.util.spec_from_file_location(
        "verify_sign_before_fit_numbers",
        Path("scripts/verify_sign_before_fit_numbers.py").resolve(),
    )
    assert v_sbf_spec is not None and v_sbf_spec.loader is not None
    v_sbf_mod = importlib.util.module_from_spec(v_sbf_spec)
    v_sbf_spec.loader.exec_module(v_sbf_mod)
    assert v_sbf_mod.main() == 0

    sbf_tar = sbf_dir / "arxiv_submission_sign_before_fit.tar.gz"
    assert sbf_tar.is_file()
    assert sbf_tar.stat().st_size <= 6 * 1024 * 1024
    with tarfile.open(sbf_tar, "r:gz") as tf:
        sbf_names = set(tf.getnames())
        assert {"main.tex", "arxiv.sty", "references.bib", "main.bbl"} <= sbf_names
        assert (
            sum(1 for n in sbf_names if n.startswith("figures/") and n.endswith(".pdf"))
            == 5
        )
        assert not any(
            n.endswith((".aux", ".log", ".out", ".blg", ".png")) for n in sbf_names
        )
        for member in tf.getmembers():
            if member.isfile() and member.name.endswith(
                (".tex", ".sty", ".bib", ".bbl")
            ):
                extracted = tf.extractfile(member)
                assert extracted is not None
                body = extracted.read().decode("utf-8", errors="ignore")
                assert "/Users/" not in body, f"Local path leak in {member.name}"


def test_sync_arxiv_from_journal_preserves_literal_begin_abstract(
    tmp_path: Path,
) -> None:
    """sync_arxiv_from_journal must never turn \\begin{abstract} into ASCII backspace."""
    pk = _load_paper_kit()
    journal_tex = tmp_path / "journal.tex"
    arxiv_tex = tmp_path / "arxiv.tex"
    journal_tex.write_text(
        "\\documentclass[twocolumn]{article}\n"
        "\\begin{document}\n"
        "\\begin{abstract}\n"
        "\\vspace{-0.45em}\n"
        "Clean abstract text.\n"
        "\\end{abstract}\n"
        "\\section{Intro}\n"
        "Body text.\n"
        "\\end{document}\n",
        encoding="utf-8",
    )
    arxiv_tex.write_text(
        "\\pdfoutput=1\n"
        "\\documentclass{article}\n"
        "\\begin{document}\n"
        "\\maketitle\n"
        "\\begin{abstract}\n"
        "Old abstract.\n"
        "\\end{abstract}\n"
        "\\end{document}\n",
        encoding="utf-8",
    )

    rep = pk.sync_journal_to_arxiv(
        journal_tex, arxiv_tex, copy_bib=False, copy_figures=False
    )
    assert rep["passed"] is True
    synced = arxiv_tex.read_text(encoding="utf-8")
    assert "\x08" not in synced
    assert "\\begin{abstract}\nClean abstract text." in synced
    assert "\\vspace{-0.45em}" not in synced


def test_set_paper_title_and_check_title_parity(tmp_path: Path) -> None:
    pk = _load_paper_kit()
    paper_dir = tmp_path / "demo_paper"
    arxiv_dir = paper_dir / "arxiv"
    arxiv_dir.mkdir(parents=True)

    journal_tex = paper_dir / "demo_paper.tex"
    journal_tex.write_text(
        "\\documentclass[twocolumn]{article}\n"
        "\\hypersetup{pdftitle={Old Title}, pdfauthor={Chen Yang}}\n"
        "\\fancyhead[C]{\\small\\color{gray!70!black}Old Short}\n"
        "\\title{\\vspace{-2em}\\Large\\textbf{Old Title\\ Old Sub}\\vspace{-0.5em}}\n"
        "\\author{Chen Yang}\n"
        "\\date{}\n"
        "\\begin{document}\n\\maketitle\n\\end{document}\n",
        encoding="utf-8",
    )
    arxiv_tex = arxiv_dir / "main.tex"
    arxiv_tex.write_text(
        "\\pdfoutput=1\n"
        "\\documentclass{article}\n"
        "\\usepackage[pdftitle={Old Title}, pdfauthor={Chen Yang}]{hyperref}\n"
        "\\title{Old Title}\n"
        "\\shorttitle{Old Short}\n"
        "\\author{Chen Yang}\n"
        "\\date{}\n"
        "\\begin{document}\n\\maketitle\n\\end{document}\n",
        encoding="utf-8",
    )
    checklist_md = arxiv_dir / "ARXIV_SUBMISSION.md"
    checklist_md.write_text(
        "# arXiv Submission Checklist: Old Title\n\n- **Title:** `Old Title`\n",
        encoding="utf-8",
    )
    companion_md = paper_dir / "demo_paper.md"
    companion_md.write_text("# Old Title\n\nSummary.\n", encoding="utf-8")

    new_title = "Parts Before Points: Anatomy-First Digital Twins for Multi-Animal Pose"
    res = pk.set_paper_title(
        paper_dir,
        new_title,
        journal_line_break_before="for",
    )
    assert res["passed"], f"set_paper_title failed: {res}"
    assert res["short_title"] == "Parts Before Points: Anatomy-First Digital Twins"
    assert len(res["updated_files"]) == 4
    assert "\\\\for Multi-Animal Pose" in journal_tex.read_text(encoding="utf-8")
    assert res["parity"]["passed"]
    assert len(res["parity"]["surfaces"]) == 7

    # Drifting companion Markdown title must be caught by check_title_parity
    companion_md.write_text("# Drifted Title\n\nSummary.\n", encoding="utf-8")
    drifted = pk.check_title_parity(paper_dir)
    assert not drifted["passed"]
    assert any("companion_md_h1" in m for m in drifted["mismatches"])


def test_audit_readability_catches_walls_marathons_and_shorthand(
    tmp_path: Path,
) -> None:
    pk = _load_paper_kit()
    dense_tex = tmp_path / "dense.tex"
    long_sent = (
        "This marathon sentence keeps adding clause after clause; "
        "it piles on details w/ telegraphic uncond. metrics; "
        "it mentions Temp. kinematics and 0-Lbl shorthand; "
        "it stretches well past seventy-five words with extra filler "
        "that forces the reader to hold too many clauses in working memory "
        "without ever pausing for breath or delivering a crisp takeaway "
        "across multiple nested clauses and redundant modifiers; "
        "finally it concludes with one more semicolon."
    )
    dense_tex.write_text(
        "\\documentclass{article}\n"
        "\\begin{document}\n"
        "\\section{Results}\n"
        f"{long_sent}\n"
        "\\end{document}\n",
        encoding="utf-8",
    )
    rep = pk.audit_readability(
        dense_tex,
        max_paragraph_words=50,
        max_sentence_words=50,
        max_semicolons_per_sentence=2,
        strict=True,
    )
    assert not rep["passed"]
    assert len(rep["long_paragraphs"]) == 1
    assert rep["long_paragraphs"][0]["line"] == 4
    assert len(rep["long_sentences"]) == 1
    assert len(rep["semicolon_sentences"]) == 1
    tokens = {h["token"] for h in rep["telegraphic_hits"]}
    assert {"w/", "uncond.", "Temp.", "0-Lbl"} <= tokens

    clean_tex = tmp_path / "clean.tex"
    clean_tex.write_text(
        "\\documentclass{article}\n"
        "\\begin{document}\n"
        "\\section{Results}\n"
        "Separating part semantics from handedness improves cross-laboratory transfer. "
        "Across three independent seeds, the zero-label model lowers median error cleanly.\n"
        "\\end{document}\n",
        encoding="utf-8",
    )
    ok = pk.audit_readability(clean_tex, strict=True)
    assert ok["passed"]
    assert ok["warning_count"] == 0


def test_paper_kit_p0_parser_boundary_and_tarball_regressions(tmp_path: Path) -> None:
    """Regression suite for boundary matching, LaTeX/BibTeX parsers, permissions & reproducible tarballs."""
    pk = _load_paper_kit()

    # 1. expect_cell_token must enforce token boundaries ('0%' must not match '100%', '0' not '920')
    errs: list[str] = []
    pk.expect_cell_token("100%", "0%", "t4", errs)
    assert len(errs) == 1
    errs.clear()
    pk.expect_cell_token("920", "0", "t3", errs)
    assert len(errs) == 1
    errs.clear()
    pk.expect_cell_token("0% (0/30)", "0%", "t4", errs)
    pk.expect_cell_token("0", "0", "t3", errs)
    assert errs == []

    # 2. round_half_up must reject NaN/Inf
    with pytest.raises(ValueError):
        pk.round_half_up(float("nan"), 2)
    with pytest.raises(ValueError):
        pk.round_half_up(float("inf"), 2)

    # 3. _atomic_write_text must preserve/use 0o644 (never leave 0o600 repo files)
    out_f = tmp_path / "atomic_mode.txt"
    pk._atomic_write_text(out_f, "hello\n")
    assert (out_f.stat().st_mode & 0o777) == 0o644

    # 4. sync_journal_to_arxiv must not double-emit float options like [tbp][htbp] and must prune orphan figures
    j_dir = tmp_path / "paper_demo"
    a_dir = j_dir / "arxiv"
    (j_dir / "figures").mkdir(parents=True)
    (a_dir / "figures").mkdir(parents=True)
    (j_dir / "figures" / "fig1.pdf").write_bytes(b"%PDF-1.4\n1\n")
    (a_dir / "figures" / "orphan.pdf").write_bytes(b"%PDF-1.4\nold\n")
    j_tex = j_dir / "demo.tex"
    a_tex = a_dir / "main.tex"
    j_tex.write_text(
        "\\documentclass[twocolumn]{article}\n"
        "\\begin{document}\n"
        "\\begin{abstract}\nClean.\n\\end{abstract}\n"
        "\\begin{figure*}[htbp]\n\\includegraphics[width=\\textwidth]{figures/fig1.pdf}\n\\end{figure*}\n"
        "\\end{document}\n",
        encoding="utf-8",
    )
    a_tex.write_text(
        "\\pdfoutput=1\n\\documentclass{article}\n\\begin{document}\n\\maketitle\n"
        "\\begin{abstract}\nOld.\n\\end{abstract}\n\\end{document}\n",
        encoding="utf-8",
    )
    rep_sync = pk.sync_journal_to_arxiv(j_tex, a_tex, copy_bib=False, copy_figures=True)
    assert rep_sync["passed"] is True
    synced_txt = a_tex.read_text(encoding="utf-8")
    assert "[tbp][htbp]" not in synced_txt
    assert "\\begin{figure}[tbp]" in synced_txt
    assert not (a_dir / "figures" / "orphan.pdf").exists()

    # 5. extract_table_rows must handle nested braces in tabular spec and escaped \&
    tbl_tex = (
        "\\begin{table}\n\\label{tab:demo}\n"
        "\\begin{tabular}[t]{@{}p{2cm}lr@{}}\n"
        "\\toprule\n"
        "A \\& B & 12 & 0\\% \\\\\n"
        "\\bottomrule\n"
        "\\end{tabular}\n\\end{table}\n"
    )
    rows = pk.extract_table_rows(tbl_tex, "tab:demo")
    assert len(rows) == 1
    assert rows[0] == ["A & B", "12", "0%"]

    # 6. _strip_latex_comments handles \\% and check_unescaped_percent handles EOL 85% and \url{%20}
    assert (
        pk._strip_latex_comments("Row 1 \\\\% trailing comment\n").strip()
        == "Row 1 \\\\"
    )
    pct_issues = pk.check_unescaped_percent(
        "Accuracy reached 85%\nSee \\url{https://example.com/a%20b} for data.\n"
    )
    assert len(pct_issues) == 1 and pct_issues[0]["line"] == 1

    # 7. audit_prose_and_math strips \verb|a != b| and preserves post-bibliography \appendix
    pm_tex = tmp_path / "pm.tex"
    pm_tex.write_text(
        "\\documentclass{article}\n\\begin{document}\n"
        "\\section{Main}\nCode uses \\verb|a != b| and Appendix~\\ref{sec:app}.\n"
        "% \\bibliography{old_refs}\n"
        "\\bibliography{refs}\n"
        "\\appendix\n"
        "\\section{Details}\\label{sec:app}\nClean appendix text.\n"
        "\\end{document}\n",
        encoding="utf-8",
    )
    pm_rep = pk.audit_prose_and_math(pm_tex, strict_tone=True)
    assert pm_rep["passed"] is True, f"Unexpected prose/math errors: {pm_rep}"

    # 8. BibTeX parser ignores % comments, handles {\"O} in quotes, and catches duplicate keys
    bib_f = tmp_path / "refs.bib"
    bib_f.write_text(
        '% @article{commented_out, author="Nobody", title="X", year="2020"}\n'
        '@article{dup2023, author="Aldarondo, Diego and {\\"O}lveczky, Bence", '
        'title="Virtual rodent", journal="Nature", year="2023"}\n'
        '@article{dup2023, author="Second, Author", title="Dup", journal="Nature", year="2024"}\n',
        encoding="utf-8",
    )
    entries = pk._parse_bib_entries(bib_f)
    assert len(entries) == 2
    assert "lveczky" in entries[0]["author"]
    bib_audit = pk.audit_citations(bib_f)
    assert not bib_audit["passed"]
    assert any("duplicate" in e.lower() for e in bib_audit["errors"])

    # 9. set_paper_title updates \fancyhead[C]{\sffamily\scriptsize\color{annolidmuted}...}
    sbf_style = tmp_path / "sbf_style"
    (sbf_style / "arxiv").mkdir(parents=True)
    jt = sbf_style / "sbf_style.tex"
    jt.write_text(
        "\\documentclass[twocolumn]{article}\n"
        "\\hypersetup{pdftitle={Old Title}, pdfauthor={Chen Yang}}\n"
        "\\fancyhead[C]{\\sffamily\\scriptsize\\color{annolidmuted}Old Short}\n"
        "\\title{Old Title}\n\\author{Chen Yang}\n\\date{}\n"
        "\\begin{document}\n\\maketitle\n\\end{document}\n",
        encoding="utf-8",
    )
    at = sbf_style / "arxiv" / "main.tex"
    at.write_text(
        "\\pdfoutput=1\n\\documentclass{article}\n"
        "\\usepackage[pdftitle={Old Title}, pdfauthor={Chen Yang}]{hyperref}\n"
        "\\title{Old Title}\n\\shorttitle{Old Short}\n\\author{Chen Yang}\n\\date{}\n"
        "\\begin{document}\n\\maketitle\n\\end{document}\n",
        encoding="utf-8",
    )
    res_t = pk.set_paper_title(sbf_style, "New Clean Title: Testing Header Sync")
    assert res_t["passed"]
    assert "Old Short" not in jt.read_text(encoding="utf-8")

    # 10. package_arxiv_tarball produces deterministic sanitized 0644 tarballs (uid=0, mtime=0)
    pkg_dir = tmp_path / "pkg_arxiv"
    (pkg_dir / "figures").mkdir(parents=True)
    (pkg_dir / "main.tex").write_text(
        "\\documentclass{article}\n\\begin{document}\nHi\n\\end{document}\n",
        encoding="utf-8",
    )
    (pkg_dir / "arxiv.sty").write_text("% sty\n", encoding="utf-8")
    (pkg_dir / "figures" / "fig1.pdf").write_bytes(b"%PDF-1.4\n")
    tar1 = tmp_path / "out1.tar.gz"
    tar2 = tmp_path / "out2.tar.gz"
    pk.package_arxiv_tarball(pkg_dir, tar1, cleanroom_verify=False, compile_first=False)
    pk.package_arxiv_tarball(pkg_dir, tar2, cleanroom_verify=False, compile_first=False)
    assert tar1.read_bytes() == tar2.read_bytes()
    with tarfile.open(tar1, "r:gz") as tf:
        for m in tf.getmembers():
            assert m.uid == 0 and m.gid == 0
            assert m.uname == "" and m.gname == ""
            assert m.mtime == 0
            assert (m.mode & 0o777) == 0o644


def test_verify_sign_before_fit_catches_injected_corruptions(tmp_path: Path) -> None:
    """Mutation test: verify_sign_before_fit_numbers must fail on corrupted table cells."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "verify_sign_before_fit_numbers",
        Path("scripts/verify_sign_before_fit_numbers.py").resolve(),
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    data = json.loads(
        Path("paper/sign_before_fit/benchmark_results.json").read_text(encoding="utf-8")
    )
    clean_path = Path("paper/sign_before_fit/sign_before_fit.tex")
    tex = clean_path.read_text(encoding="utf-8")
    assert mod._verify_tex(clean_path, data) == []

    # Mutate Table 4 0% -> 100% (previously bypassed by substring '0%' in '100%')
    mutated_t4 = tex.replace("0\\% (0/100, NG)", "100\\% (100/100, NG)", 1)
    assert mutated_t4 != tex
    p_t4 = tmp_path / "mut_t4.tex"
    p_t4.write_text(mutated_t4, encoding="utf-8")
    assert len(mod._verify_tex(p_t4, data)) >= 1

    # Mutate Table 3 0 Dale violations -> 920 (previously bypassed by substring '0' in '920')
    mutated_t3 = tex.replace("& \\textbf{0} & 0.935", "& \\textbf{920} & 0.935", 1)
    assert mutated_t3 != tex
    p_t3 = tmp_path / "mut_t3.tex"
    p_t3.write_text(mutated_t3, encoding="utf-8")
    assert len(mod._verify_tex(p_t3, data)) >= 1
