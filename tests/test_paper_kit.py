"""Tests for scripts/paper_kit.py manuscript auditing and arXiv scaffolding."""

from __future__ import annotations

import importlib.util
from pathlib import Path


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
    skill_md = Path(".agents/skills/research-paper-studio/SKILL.md")
    arxiv_sty = Path(".agents/skills/research-paper-studio/templates/arxiv.sty")
    assert skill_md.is_file()
    assert arxiv_sty.is_file()
    text = skill_md.read_text(encoding="utf-8")
    assert "name: research-paper-studio" in text
    assert "paper_kit.py" in text
    assert "audit-prose-math" in text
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
