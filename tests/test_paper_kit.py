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
    assert rep["bib_cited_count"] == 36
    assert rep["bib_defined_count"] == 36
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
