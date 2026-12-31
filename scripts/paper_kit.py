#!/usr/bin/env python3
"""Reusable LaTeX manuscript auditing, styling, review tracking, and arXiv packaging CLI.

Distilled from Annolid's publication workflows to accelerate future research papers
(Nature Methods 2-column & classic arXiv AutoTeX 1-column packages) and keep
manuscript quality deterministically regression-testable across time.

Subcommands:
  audit             Audit Abstract length/citations, BibTeX/bibitem completeness, ASCII
                    purity, machine-local path leaks, and optional pdflatex compile checks.
  audit-citations   Parse .bib/.tex references, catch fake repo @techreports, unverified
                    Annolid co-authors, initial-only author lists, and export search queries.
  audit-prose-math  Audit scholarly tone (no exclamation marks, no ALL-CAPS shouting,
                    hype warnings) and mathematical hygiene (duplicate labels, undefined
                    refs, unreferenced eq/theorem labels, and theorem-to-proof parity).
  audit-title-style Audit title quality/length/hype, author line breaks, volatile \\date{\\today},
                    unescaped %, tabular column specs, governance sections, and scratch leaks.
  audit-figures     Audit PDF figure sizes (<=6 MB), SHA-256 sync with arxiv/figures/, and
                    (when PyMuPDF is installed) print-scale minimum/median font sizes.
  check-sync        Verify citation-key, bibliography-key, abstract, math/proof, and PDF
                    metadata parity between two manuscript editions.
  sync-arxiv        Deterministically sync body, .bib, and PDF figures from a 2-column
                    journal .tex into a 1-column arXiv main.tex and verify edition sync.
  snapshot          Run full manuscript gates, compare against paper_quality_history.json
                    to catch regressions across time, and optionally record a new snapshot.
  record-review     Append a structured multi-expert peer-review round (scores, P0/P1/P2
                    counts, editorial decision) to paper_quality_history.json.
  render-sheets     Render a compiled PDF into compact multi-page PNG contact sheets for
                    rapid visual inspection.
  init-arxiv        Scaffold a clean arXiv submission directory from the shared arxiv.sty
                    template (including Makefile and ARXIV_SUBMISSION.md).
  package-arxiv     Compile main.tex + BibTeX, build a clean COPYFILE_DISABLE=1 arXiv
                    upload .tar.gz (excluding PDFs/PNGs/aux), and run an isolated
                    clean-room arXiv AutoTeX pdflatex-only verification build.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import tarfile
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ARXIV_STY = (
    REPO_ROOT
    / ".agents"
    / "skills"
    / "research-paper-studio"
    / "templates"
    / "arxiv.sty"
)
LOCAL_PATH_PATTERNS = (
    re.compile(r"/Users/[A-Za-z0-9._-]+/"),
    re.compile(r"/home/[A-Za-z0-9._-]+/"),
    re.compile(r"[A-Za-z]:\\Users\\[A-Za-z0-9._-]+\\"),
)


def _strip_latex_comments(text: str) -> str:
    lines: List[str] = []
    for line in text.splitlines():
        # Strip unescaped % comments while preserving escaped \% and line breaks \\%
        cleaned = re.sub(r"((?<!\\)(?:\\\\)*)%.*$", r"\1", line)
        lines.append(cleaned)
    return "\n".join(lines)


def _extract_abstract_block(tex: str) -> str:
    m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, flags=re.S)
    if m:
        return m.group(1)
    m = re.search(
        r"\\begin\{tcolorbox\}\[[^\]]*abstractbox[^\]]*\](.*?)\\end\{tcolorbox\}",
        tex,
        flags=re.S,
    )
    if m:
        return m.group(1)
    return ""


def _approx_latex_word_count(snippet: str) -> int:
    s = _strip_latex_comments(snippet)
    # Remove banner heading inside tcolorbox abstracts if present
    s = re.sub(
        r"\\noindent\{\\sffamily\\bfseries\\small\\color\{[^}]+\}\s*ABSTRACT\}\\par\\vspace\{[^}]+\}",
        " ",
        s,
    )
    # Preserve single-token LaTeX constructs before stripping commands
    s = (
        s.replace("{,}", ",")
        .replace("\\_", "_")
        .replace("\\%", "%")
        .replace("\\&", "&")
    )
    s = s.replace("\\,", " ").replace("\\ ", " ")
    s = re.sub(r"\\(?:to|rightarrow|leftrightarrow)\b", "->", s)
    # Collapse common formatting wrappers while retaining inner text
    for _ in range(3):
        s = re.sub(
            r"\\(?:textbf|emph|textit|texttt|code|text|mathrm|mathcal|best)\{([^{}]*)\}",
            r"\1",
            s,
        )
    s = re.sub(r"\\href\{[^}]*\}\{([^{}]*)\}", r"\1", s)
    # Keep subscripted symbols (e.g. \Delta_{arena}, p_{MC}) as one token
    s = re.sub(r"([A-Za-z0-9]+)_\{?([A-Za-z0-9]+)\}?", r"\1_\2", s)
    s = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?", "", s)
    s = re.sub(r"[{}$\\~]", "", s)
    s = s.replace("---", " ").replace("--", "-")
    tokens = [
        tok
        for tok in re.split(r"\s+", s.strip())
        if tok and not re.fullmatch(r"[-.,;:!?()\[\]<>]+", tok)
    ]
    return len(tokens)


def _parse_bib_keys(bib_path: Path) -> Set[str]:
    return {e["key"] for e in _parse_bib_entries(bib_path)}


def _collect_defined_and_cited_keys(
    tex_path: Path, tex: str
) -> Tuple[Set[str], Set[str]]:
    clean = _strip_latex_comments(tex)
    cited: Set[str] = set()
    for grp in re.findall(
        r"\\(?:[Cc]ite(?:t|p|author|year|yearpar|alp|alt)?|nocite)\*?(?:\[[^\]]*\])*\{([^}]+)\}",
        clean,
    ):
        for key in grp.split(","):
            k = key.strip()
            if k:
                cited.add(k)

    defined: Set[str] = set(re.findall(r"\\bibitem(?:\[[^\]]*\])?\{([^}]+)\}", clean))
    for bib_grp in re.findall(r"\\bibliography\{([^}]+)\}", clean):
        for name in bib_grp.split(","):
            stem = name.strip()
            if not stem:
                continue
            cand = tex_path.parent / (stem if stem.endswith(".bib") else f"{stem}.bib")
            if cand.is_file():
                defined.update(_parse_bib_keys(cand))
    return defined, cited


def _scan_non_ascii(path: Path) -> List[Dict[str, Any]]:
    raw = path.read_bytes()
    issues: List[Dict[str, Any]] = []
    line_no = 1
    col_no = 1
    for byte in raw:
        if byte == 10:
            line_no += 1
            col_no = 1
            continue
        if byte > 127:
            issues.append({"line": line_no, "col": col_no, "byte": byte})
            if len(issues) >= 10:
                break
        col_no += 1
    return issues


def _scan_local_path_leaks(paths: List[Path]) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    for p in paths:
        if not p.is_file():
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        for idx, line in enumerate(text.splitlines(), 1):
            for pat in LOCAL_PATH_PATTERNS:
                m = pat.search(line)
                if m:
                    hits.append({"file": str(p), "line": idx, "match": m.group(0)})
    return hits


def _parse_pdflatex_log(log_text: str) -> Dict[str, Any]:
    warnings = [
        line.strip()
        for line in log_text.splitlines()
        if "Warning:" in line or "Undefined" in line or "Missing character:" in line
    ]
    overfull = [
        line.strip()
        for line in log_text.splitlines()
        if line.lstrip().startswith(("Overfull \\hbox", "Overfull \\vbox"))
    ]
    pages: Optional[int] = None
    m = re.search(r"Output written on [^\n]+\((\d+)\s+pages?", log_text)
    if not m:
        joined = log_text.replace("\n", "")
        m = re.search(r"Output written on .+?\.pdf\s*\((\d+)\s+pages?", joined)
    if m:
        pages = int(m.group(1))
    return {
        "pages": pages,
        "warning_count": len(warnings),
        "warnings": warnings[:20],
        "overfull_count": len(overfull),
        "overfull": overfull[:20],
    }


def _run_tex_compile(
    work_dir: Path,
    tex_filename: str,
    *,
    run_bibtex: bool,
    passes_after_bib: int = 3,
    timeout_sec: int = 120,
) -> Dict[str, Any]:
    stem = Path(tex_filename).stem
    cmd_pdf = [
        "pdflatex",
        "-interaction=nonstopmode",
        "-halt-on-error",
        tex_filename,
    ]
    proc = subprocess.run(
        cmd_pdf,
        cwd=work_dir,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        timeout=timeout_sec,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"pdflatex pass 1 failed (exit {proc.returncode}):\n{proc.stdout[-1200:]}"
        )

    bib_output = ""
    if run_bibtex:
        bproc = subprocess.run(
            ["bibtex", stem],
            cwd=work_dir,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            timeout=timeout_sec,
        )
        bib_output = bproc.stdout + bproc.stderr
        if bproc.returncode != 0:
            raise RuntimeError(
                f"bibtex failed (exit {bproc.returncode}):\n{bib_output}"
            )

    last_stdout = proc.stdout
    total_follow = passes_after_bib if run_bibtex else 2
    for idx in range(total_follow):
        proc = subprocess.run(
            cmd_pdf,
            cwd=work_dir,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            timeout=timeout_sec,
        )
        last_stdout = proc.stdout
        if proc.returncode != 0:
            raise RuntimeError(
                f"pdflatex pass {idx + 2} failed (exit {proc.returncode}):\n{last_stdout[-1200:]}"
            )

    parsed = _parse_pdflatex_log(last_stdout)
    parsed["bibtex_ran"] = run_bibtex
    parsed["bibtex_warnings"] = [
        line.strip()
        for line in bib_output.splitlines()
        if "Warning--" in line or "error message" in line.lower()
    ]
    return parsed


def audit_manuscript(
    tex_path: Path,
    *,
    max_abstract_words: int = 200,
    require_ascii: bool = False,
    compile_pdf: bool = False,
) -> Dict[str, Any]:
    """Run deterministic structural, citation, hygiene, and optional compile checks."""
    tex_path = tex_path.resolve()
    if not tex_path.is_file():
        raise FileNotFoundError(f"TeX file not found: {tex_path}")
    tex = tex_path.read_text(encoding="utf-8")

    abs_raw = _extract_abstract_block(tex)
    abs_words = _approx_latex_word_count(abs_raw) if abs_raw else 0
    abs_cites = re.findall(
        r"\\cite(?:t|p|author|year|alp|alt)?\*?(?:\[[^\]]*\])*\{([^}]+)\}",
        _strip_latex_comments(abs_raw),
    )

    defined_keys, cited_keys = _collect_defined_and_cited_keys(tex_path, tex)
    uncited = sorted(defined_keys - cited_keys)
    missing = sorted(cited_keys - defined_keys)

    sibling_sources = [tex_path]
    for ext in ("*.sty", "*.bib", "*.bbl"):
        sibling_sources.extend(sorted(tex_path.parent.glob(ext)))

    non_ascii_map: Dict[str, List[Dict[str, Any]]] = {}
    for src in sibling_sources:
        issues = _scan_non_ascii(src)
        if issues:
            non_ascii_map[src.name] = issues

    path_leaks = _scan_local_path_leaks(sibling_sources)
    has_pdfoutput = bool(
        re.search(r"\\pdfoutput\s*=\s*1", "\n".join(tex.splitlines()[:10]))
    )

    compile_info: Optional[Dict[str, Any]] = None
    if compile_pdf:
        with tempfile.TemporaryDirectory(prefix="paper_kit_audit_") as tmp:
            tmp_dir = Path(tmp)
            work = tmp_dir / "work"
            shutil.copytree(
                tex_path.parent,
                work,
                dirs_exist_ok=True,
                ignore=shutil.ignore_patterns(
                    "arxiv",
                    "*.tar.gz",
                    "*.aux",
                    "*.bbl",
                    "*.blg",
                    "*.log",
                    "*.out",
                    "*.toc",
                    "*.fls",
                    "*.fdb_latexmk",
                ),
            )
            uses_bib = bool(
                re.search(r"\\bibliography\{[^}]+\}", _strip_latex_comments(tex))
            )
            compile_info = _run_tex_compile(work, tex_path.name, run_bibtex=uses_bib)

    failures: List[str] = []
    if not abs_raw:
        failures.append("No abstract environment or abstractbox found.")
    elif abs_words > max_abstract_words:
        failures.append(
            f"Abstract word count ({abs_words}) exceeds limit ({max_abstract_words})."
        )
    if abs_cites:
        failures.append(f"Found {len(abs_cites)} citation command(s) inside Abstract.")
    if missing:
        failures.append(f"Missing bibliography entries for cited keys: {missing}")
    if uncited:
        failures.append(f"Uncited bibliography entries: {uncited}")
    if require_ascii and non_ascii_map:
        failures.append(f"Non-ASCII bytes found in: {sorted(non_ascii_map.keys())}")
    if path_leaks:
        failures.append(f"Machine-local path leaks detected: {len(path_leaks)}")
    if compile_info is not None:
        if compile_info["warning_count"] > 0:
            failures.append(
                f"pdflatex emitted {compile_info['warning_count']} warning(s)."
            )
        if compile_info["overfull_count"] > 0:
            failures.append(
                f"pdflatex emitted {compile_info['overfull_count']} overfull hbox(es)."
            )
        if compile_info["bibtex_warnings"]:
            failures.append(
                f"bibtex emitted {len(compile_info['bibtex_warnings'])} warning(s)."
            )

    return {
        "passed": len(failures) == 0,
        "tex_file": str(tex_path),
        "has_pdfoutput_1": has_pdfoutput,
        "abstract_approx_words": abs_words,
        "abstract_max_words": max_abstract_words,
        "abstract_citations": len(abs_cites),
        "bib_defined_count": len(defined_keys),
        "bib_cited_count": len(cited_keys),
        "bib_uncited": uncited,
        "bib_missing": missing,
        "non_ascii_files": non_ascii_map,
        "local_path_leaks": path_leaks,
        "compile": compile_info,
        "failures": failures,
    }


def render_contact_sheets(
    pdf_path: Path,
    out_dir: Path,
    *,
    dpi: int = 130,
    cols: int = 2,
    rows: int = 2,
) -> Dict[str, Any]:
    """Render PDF pages to compact PNG contact sheets for fast visual inspection."""
    from PIL import Image

    pdf_path = pdf_path.resolve()
    out_dir = out_dir.resolve()
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="paper_kit_pages_") as tmp:
        prefix = Path(tmp) / "page"
        proc = subprocess.run(
            ["pdftoppm", "-png", "-r", str(int(dpi)), str(pdf_path), str(prefix)],
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"pdftoppm failed: {proc.stderr}")
        pages = sorted(Path(tmp).glob("page-*.png"))
        if not pages:
            raise RuntimeError("pdftoppm produced zero pages.")

        per_sheet = max(1, int(cols) * int(rows))
        sheet_paths: List[str] = []
        for s_idx in range(0, len(pages), per_sheet):
            batch = pages[s_idx : s_idx + per_sheet]
            imgs = [Image.open(p) for p in batch]
            w = max(im.width for im in imgs)
            h = max(im.height for im in imgs)
            canvas = Image.new("RGB", (w * cols, h * rows), "white")
            for k, im in enumerate(imgs):
                canvas.paste(im, ((k % cols) * w, (k // cols) * h))
                im.close()
            canvas.thumbnail((2200, 2800))
            out_file = out_dir / f"sheet_{(s_idx // per_sheet) + 1:02d}.png"
            canvas.save(out_file)
            sheet_paths.append(str(out_file))

    return {
        "pdf_file": str(pdf_path),
        "total_pages": len(pages),
        "sheets": sheet_paths,
    }


def init_arxiv_scaffold(
    target_dir: Path,
    *,
    title: str,
    subtitle: str,
    author: str,
    affiliation: str,
    email: str,
    figures_dir: Optional[Path] = None,
    sty_source: Path = DEFAULT_ARXIV_STY,
) -> Dict[str, Any]:
    """Scaffold a clean, upload-ready arXiv LaTeX template directory."""
    target_dir = target_dir.resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    fig_out = target_dir / "figures"
    fig_out.mkdir(exist_ok=True)

    if not sty_source.is_file():
        raise FileNotFoundError(f"Template arxiv.sty not found at: {sty_source}")
    shutil.copy2(sty_source, target_dir / "arxiv.sty")

    copied_figs: List[str] = []
    if figures_dir is not None:
        src_figs = figures_dir.resolve()
        for pdf_fig in sorted(src_figs.glob("*.pdf")):
            shutil.copy2(pdf_fig, fig_out / pdf_fig.name)
            copied_figs.append(f"figures/{pdf_fig.name}")

    full_title = f"{title}: {subtitle}" if subtitle else title
    short_title = title if len(title) <= 64 else title[:61].rstrip() + "..."
    clean_email = email.strip().replace("{", "").replace("}", "")
    subtitle_line = f"\\subtitle{{{subtitle}}}\n" if subtitle else ""

    main_tex = (
        "\\pdfoutput=1\n"
        "\\documentclass[10pt]{article}\n\n"
        "\\usepackage{arxiv}\n"
        "\\usepackage[\n"
        "  colorlinks=true,\n"
        "  linkcolor=arxivteal,\n"
        "  citecolor=arxivteal,\n"
        "  urlcolor=arxivteal,\n"
        f"  pdftitle={{{full_title}}},\n"
        f"  pdfauthor={{{author}}}\n"
        "]{hyperref}\n\n"
        "\\graphicspath{{figures/}}\n\n"
        f"\\title{{{title}}}\n"
        f"{subtitle_line}"
        f"\\shorttitle{{{short_title}}}\n"
        "\\headertag{Preprint}\n\n"
        "\\author{%\n"
        f"  \\textbf{{{author}}}\\\\\n"
        f"  {affiliation}\\\\\n"
        f"  \\href{{mailto:{clean_email}}}{{\\texttt{{{clean_email}}}}}%\n"
        "}\n"
        "\\date{}\n\n"
        "\\begin{document}\n\n"
        "\\maketitle\n\n"
        "\\begin{abstract}\n"
        "Replace with a concise, citation-free abstract (<= 200 words).\n"
        "\\end{abstract}\n\n"
        "\\section{Introduction}\n"
        "Introduce the scientific question and quantitative contributions.\n\n"
        "\\bibliographystyle{unsrtnat}\n"
        "\\bibliography{references}\n\n"
        "\\end{document}\n"
    )
    (target_dir / "main.tex").write_text(main_tex, encoding="utf-8")

    if not (target_dir / "references.bib").exists():
        (target_dir / "references.bib").write_text(
            "% Add BibTeX entries here (pure ASCII LaTeX accents).\n",
            encoding="utf-8",
        )

    slug = target_dir.parent.name if target_dir.name == "arxiv" else target_dir.name
    tarball_name = (
        f"../arxiv_submission_{slug}.tar.gz"
        if slug and slug not in (".", "/")
        else "../arxiv_submission.tar.gz"
    )
    makefile = (
        f"TARBALL = {tarball_name}\n\n"
        ".PHONY: all pdf bundle clean\n\n"
        "all: pdf bundle\n\n"
        "pdf: main.tex arxiv.sty references.bib\n"
        "\tpdflatex -interaction=nonstopmode -halt-on-error main.tex\n"
        "\tbibtex main\n"
        "\tpdflatex -interaction=nonstopmode -halt-on-error main.tex\n"
        "\tpdflatex -interaction=nonstopmode -halt-on-error main.tex\n"
        "\tpdflatex -interaction=nonstopmode -halt-on-error main.tex\n\n"
        "bundle: pdf\n"
        "\tpython3 ../../../scripts/paper_kit.py package-arxiv . --output $(TARBALL)\n\n"
        "clean:\n"
        "\trm -f main.aux main.blg main.log main.out main.toc main.fls main.fdb_latexmk\n"
    )
    (target_dir / "Makefile").write_text(makefile, encoding="utf-8")

    submission_md = (
        f"# arXiv Submission Checklist: {full_title}\n\n"
        f"- **Title:** `{full_title}`\n"
        f"- **Author:** `{author}`\n"
        f"- **Affiliation:** `{affiliation}`\n"
        f"- **Email:** `{clean_email}`\n"
        "- **Primary Category:** `cs.CV`\n"
        "- **Cross-List Categories:** `q-bio.NC`, `cs.AI`, `stat.ML`\n"
    )
    (target_dir / "ARXIV_SUBMISSION.md").write_text(submission_md, encoding="utf-8")

    return {
        "target_dir": str(target_dir),
        "created_files": [
            "arxiv.sty",
            "main.tex",
            "references.bib",
            "Makefile",
            "ARXIV_SUBMISSION.md",
        ],
        "copied_figures": copied_figs,
    }


def package_arxiv_tarball(
    arxiv_dir: Path,
    output_tarball: Path,
    *,
    tex_filename: str = "main.tex",
    cleanroom_verify: bool = True,
    compile_first: bool = True,
) -> Dict[str, Any]:
    """Compile arXiv bundle, pack deterministic sanitized 0644 tarball, and verify clean-room AutoTeX."""
    arxiv_dir = arxiv_dir.resolve()
    output_tarball = output_tarball.resolve()
    tex_file = arxiv_dir / tex_filename
    if not tex_file.is_file():
        raise FileNotFoundError(f"Main TeX file not found: {tex_file}")

    tex_content = tex_file.read_text(encoding="utf-8")
    clean_tex = _strip_latex_comments(tex_content)
    uses_bib = bool(re.search(r"\\bibliography\{[^}]+\}", clean_tex))

    local_build: Optional[Dict[str, Any]] = None
    if compile_first:
        local_build = _run_tex_compile(arxiv_dir, tex_filename, run_bibtex=uses_bib)
        stem = tex_file.stem
        for suffix in (".aux", ".blg", ".log", ".out", ".toc", ".fls", ".fdb_latexmk"):
            aux = arxiv_dir / f"{stem}{suffix}"
            if aux.exists():
                aux.unlink()

    # Collect strictly arXiv-allowed upload files (no compiled main.pdf, no PNG, no .DS_Store)
    candidate_members: List[Path] = [tex_file]
    for inc in re.findall(r"\\(?:input|include)\{([^}]+)\}", clean_tex):
        rel_inc = inc.strip()
        if not rel_inc:
            continue
        inc_path = arxiv_dir / (
            rel_inc if rel_inc.endswith(".tex") else f"{rel_inc}.tex"
        )
        if inc_path.is_file() and inc_path not in candidate_members:
            candidate_members.append(inc_path)
    for pattern in ("*.sty", "*.cls", "*.bst", "*.bib", "*.bbl"):
        for cand in sorted(arxiv_dir.glob(pattern)):
            if cand not in candidate_members:
                candidate_members.append(cand)
    fig_dir = arxiv_dir / "figures"
    if fig_dir.is_dir():
        for pdf_fig in sorted(fig_dir.glob("*.pdf")):
            candidate_members.append(pdf_fig)

    # Reject symlinks escaping arxiv_dir and sort deterministically by POSIX archive path
    resolved_members: List[Tuple[str, Path]] = []
    seen_rel: Set[str] = set()
    for item in candidate_members:
        resolved_item = item.resolve()
        try:
            resolved_item.relative_to(arxiv_dir)
        except ValueError as exc:
            raise ValueError(
                f"Refusing to package file outside arxiv_dir: {item} -> {resolved_item}"
            ) from exc
        rel = item.relative_to(arxiv_dir).as_posix()
        if rel not in seen_rel:
            seen_rel.add(rel)
            resolved_members.append((rel, item))
    resolved_members.sort(key=lambda pair: pair[0])

    def _normalize_tarinfo(ti: tarfile.TarInfo) -> tarfile.TarInfo:
        ti.uid = 0
        ti.gid = 0
        ti.uname = ""
        ti.gname = ""
        ti.mtime = 0
        ti.mode = 0o755 if ti.isdir() else 0o644
        return ti

    output_tarball.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{output_tarball.name}.",
        suffix=".tmp",
        dir=str(output_tarball.parent),
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with tmp_path.open("wb") as raw_fh:
            with gzip.GzipFile(
                filename="", mode="wb", fileobj=raw_fh, mtime=0
            ) as gz_fh:
                with tarfile.open(fileobj=gz_fh, mode="w") as tf:
                    for rel, item in resolved_members:
                        tf.add(item, arcname=rel, filter=_normalize_tarinfo)
        os.chmod(tmp_path, 0o644)

        cleanroom_info: Optional[Dict[str, Any]] = None
        if cleanroom_verify:
            with tempfile.TemporaryDirectory(prefix="arxiv_cleanroom_") as tmp:
                cr_dir = Path(tmp)
                with tarfile.open(tmp_path, "r:gz") as tf:
                    for m in tf.getmembers():
                        if m.name.startswith("/") or ".." in Path(m.name).parts:
                            raise ValueError(f"Unsafe archive member: {m.name}")
                    try:
                        tf.extractall(cr_dir, filter="data")
                    except TypeError:
                        tf.extractall(cr_dir)
                # Mimic arXiv AutoTeX: pdflatex ONLY (no bibtex; relies on packaged .bbl)
                cleanroom_info = _run_tex_compile(
                    cr_dir, tex_filename, run_bibtex=False
                )

        os.replace(tmp_path, output_tarball)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    local_ok = local_build is None or (
        local_build["warning_count"] == 0
        and local_build["overfull_count"] == 0
        and not local_build["bibtex_warnings"]
        and local_build["pages"] is not None
    )
    cleanroom_ok = cleanroom_info is None or (
        cleanroom_info["warning_count"] == 0
        and cleanroom_info["overfull_count"] == 0
        and cleanroom_info["pages"] is not None
        and (local_build is None or cleanroom_info["pages"] == local_build["pages"])
    )
    passed = bool(local_ok and cleanroom_ok)
    return {
        "passed": passed,
        "tarball": str(output_tarball),
        "tarball_bytes": output_tarball.stat().st_size,
        "members": [rel for rel, _ in resolved_members],
        "local_build": local_build,
        "cleanroom_autotex": cleanroom_info,
    }


def _parse_bib_entries(bib_path: Path) -> List[Dict[str, Any]]:
    """Parse BibTeX entries into structured dicts without third-party dependencies."""
    raw_text = bib_path.read_text(encoding="utf-8")
    # Strip full-line % comments so commented-out @article entries are ignored
    text = "\n".join(
        "" if ln.lstrip().startswith("%") else ln for ln in raw_text.splitlines()
    )
    entries: List[Dict[str, Any]] = []
    pos = 0
    n = len(text)
    while pos < n:
        m = re.search(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", text[pos:])
        if not m:
            break
        entry_type = m.group(1).lower()
        key = m.group(2).strip()
        start_body = pos + m.end()
        depth = 1
        idx = start_body
        while idx < n and depth > 0:
            ch = text[idx]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            idx += 1
        body = text[start_body : idx - 1]
        pos = idx
        if entry_type in {"comment", "string", "preamble"}:
            continue

        fields: Dict[str, str] = {}
        fpos = 0
        bn = len(body)
        while fpos < bn:
            fm = re.search(r"([A-Za-z][A-Za-z0-9_-]*)\s*=\s*", body[fpos:])
            if not fm:
                break
            fname = fm.group(1).lower()
            vstart = fpos + fm.end()
            while vstart < bn and body[vstart].isspace():
                vstart += 1
            if vstart >= bn:
                break
            if body[vstart] == "{":
                d = 1
                j = vstart + 1
                while j < bn and d > 0:
                    if body[j] == "{":
                        d += 1
                    elif body[j] == "}":
                        d -= 1
                    j += 1
                val = body[vstart + 1 : j - 1].strip()
                fpos = j
            elif body[vstart] == '"':
                j = vstart + 1
                qd = 0
                while j < bn:
                    c = body[j]
                    if c == "{":
                        qd += 1
                    elif c == "}" and qd > 0:
                        qd -= 1
                    elif c == '"' and qd == 0:
                        break
                    j += 1
                val = body[vstart + 1 : j].strip()
                fpos = j + 1
            else:
                j = vstart
                while j < bn and body[j] not in ",\n\r":
                    j += 1
                val = body[vstart:j].strip()
                fpos = j + 1
            fields[fname] = re.sub(r"\s+", " ", val)

        entries.append(
            {
                "key": key,
                "entry_type": entry_type,
                "fields": fields,
                "author": fields.get("author", ""),
            }
        )
    return entries


def _canonical_annolid_surnames(repo_root: Path = REPO_ROOT) -> Set[str]:
    """Read verified Annolid author surnames from repository README.md BibTeX blocks."""
    readme = repo_root / "README.md"
    surnames: Set[str] = {"yang", "cleland", "forest", "einhorn"}
    if not readme.is_file():
        return surnames
    text = readme.read_text(encoding="utf-8", errors="ignore")
    for block in re.findall(r"```bibtex(.*?)```", text, flags=re.S):
        for author_field in re.findall(r"author\s*=\s*\{([^}]+)\}", block, flags=re.I):
            for person in re.split(r"\s+and\s+", author_field):
                p = person.strip()
                if not p:
                    continue
                if "," in p:
                    surname = p.split(",", 1)[0].strip()
                else:
                    surname = p.split()[-1].strip()
                if surname:
                    surnames.add(surname.lower())
    return surnames


def _extract_surnames_from_bibtex_author(author_field: str) -> List[str]:
    out: List[str] = []
    for person in re.split(r"\s+and\s+", author_field):
        p = person.strip().strip("{}")
        if not p:
            continue
        if "," in p:
            out.append(p.split(",", 1)[0].strip())
        else:
            out.append(p.split()[-1].strip())
    return out


def _all_authors_initial_only(author_field: str) -> bool:
    people = [p.strip() for p in re.split(r"\s+and\s+", author_field) if p.strip()]
    if len(people) < 2:
        return False
    checked = 0
    for p in people:
        if p.startswith("{") and p.endswith("}"):
            continue
        if "," in p:
            given = p.split(",", 1)[1].strip()
        else:
            parts = p.split()
            given = " ".join(parts[:-1]) if len(parts) > 1 else ""
        if not given:
            continue
        checked += 1
        # Check if every given-name token is just an initial like "X." or "M."
        tokens = [t for t in re.split(r"[\s.-]+", given) if t]
        if not tokens or any(len(t) > 1 for t in tokens):
            return False
    return checked >= 2


def audit_citations(
    path: Path,
    *,
    repo_root: Path = REPO_ROOT,
) -> Dict[str, Any]:
    """Audit BibTeX references for common hallucination and metadata issues."""
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Citation source not found: {path}")

    bib_files: List[Path] = []
    if path.suffix.lower() == ".bib":
        bib_files = [path]
    elif path.suffix.lower() == ".tex":
        tex = _strip_latex_comments(path.read_text(encoding="utf-8"))
        for bib_grp in re.findall(r"\\bibliography\{([^}]+)\}", tex):
            for name in bib_grp.split(","):
                stem = name.strip()
                cand = path.parent / (stem if stem.endswith(".bib") else f"{stem}.bib")
                if cand.is_file():
                    bib_files.append(cand)
        if not bib_files:
            raise ValueError(
                f"No external .bib file referenced by {path.name}; pass a .bib file directly."
            )
    else:
        raise ValueError(f"Unsupported citation source extension: {path.suffix}")

    allowed_annolid = _canonical_annolid_surnames(repo_root)
    records: List[Dict[str, Any]] = []
    hard_errors: List[str] = []
    warnings: List[str] = []

    seen_keys: Set[str] = set()
    for bf in bib_files:
        for entry in _parse_bib_entries(bf):
            key = entry["key"]
            if key in seen_keys:
                hard_errors.append(f"{key}: duplicate BibTeX entry key in {bf.name}.")
            seen_keys.add(key)
            etype = entry["entry_type"]
            fields = entry["fields"]
            author = fields.get("author", "")
            title = fields.get("title", "")
            venue = (
                fields.get("journal")
                or fields.get("booktitle")
                or fields.get("publisher")
                or fields.get("institution")
                or fields.get("howpublished")
                or ""
            )
            year = fields.get("year", "")
            note = fields.get("note", "")
            flags: List[str] = []

            # 1. Catch internal repository notes disguised as standalone @techreport
            combined_meta = f"{venue} {note} {fields.get('howpublished', '')}"
            if etype == "techreport" and re.search(
                r"paper/[A-Za-z0-9_\\-]+/?", combined_meta
            ):
                msg = (
                    f"{key}: internal repo path referenced as standalone @techreport; "
                    "cite the official software/arXiv paper and list repo path in prose instead."
                )
                flags.append("internal_repo_techreport")
                hard_errors.append(msg)

            # 2. Catch unverified Annolid co-authors (cross-checked against README.md)
            if (
                "annolid" in title.lower()
                or "healthonrails/annolid" in combined_meta.lower()
            ):
                surnames = _extract_surnames_from_bibtex_author(author)
                unknown = [
                    s
                    for s in surnames
                    if s.lower() not in allowed_annolid and "team" not in s.lower()
                ]
                if unknown:
                    msg = (
                        f"{key}: unverified Annolid author surname(s) {unknown}; "
                        f"expected subset of {sorted(allowed_annolid)} per README.md."
                    )
                    flags.append("unverified_annolid_author")
                    hard_errors.append(msg)

            # 3. Catch multi-year software range placeholders (e.g., 2024--2026)
            if re.search(r"\d{4}\s*--\s*\d{4}", year):
                msg = f"{key}: multi-year range ({year!r}) in year field; use exact publication year."
                flags.append("year_range")
                hard_errors.append(msg)

            # 4. Warn when all authors in a BibTeX entry are initial-only (hallucination risk)
            if _all_authors_initial_only(author):
                msg = (
                    f"{key}: all authors use initial-only given names ({author!r}); "
                    "verify full author names against arXiv/CrossRef/PubMed."
                )
                flags.append("initial_only_authors")
                warnings.append(msg)

            clean_title = re.sub(r"[{}]", "", title)
            first_surname = (
                _extract_surnames_from_bibtex_author(author)[0] if author else ""
            )
            query = f'"{clean_title}" {first_surname} {year} exact authors venue pages'.strip()
            records.append(
                {
                    "key": key,
                    "entry_type": etype,
                    "author": author,
                    "title": clean_title,
                    "venue": venue,
                    "year": year,
                    "flags": flags,
                    "search_query": query,
                }
            )

    return {
        "passed": len(hard_errors) == 0,
        "source": str(path),
        "entry_count": len(records),
        "error_count": len(hard_errors),
        "warning_count": len(warnings),
        "errors": hard_errors,
        "warnings": warnings,
        "entries": records,
    }


def _extract_hyperref_meta(tex: str) -> Dict[str, Optional[str]]:
    out: Dict[str, Optional[str]] = {"pdftitle": None, "pdfauthor": None}
    for key in ("pdftitle", "pdfauthor"):
        m = re.search(rf"{key}\s*=\s*\{{([^}}]+)\}}", tex)
        if m:
            out[key] = m.group(1).strip()
    return out


_THEOREM_LIKE_ENVS = ("theorem", "proposition", "lemma", "corollary")
_SHOUTING_WORDS_RE = re.compile(
    r"\b("
    r"BOTH|STILL|ZERO|PLUS|NEVER|ALWAYS|ONLY|MUST|EVERY|HUGE|MASSIVE|"
    r"AMAZING|INCREDIBLE|BREAKTHROUGH|REVOLUTIONARY|DRAMATICALLY|"
    r"COMPLETELY|LITERALLY|ACTUALLY|SIMPLY|JUST|REALLY|VERY|"
    r"NOT|AND|BUT|DOES|DID|CANNOT|WILL|EVERYTHING|NOTHING|INSTEAD"
    r")\b"
)
_HYPE_TERMS_RE = re.compile(
    r"\b("
    r"groundbreaking|game-changing|paradigm-shifting|revolutionary|"
    r"unprecedented|stunning|astonishing|mind-blowing|"
    r"dramatically\s+outperforms|effortlessly|seamlessly|crushes|demolishes"
    r")\b",
    flags=re.IGNORECASE,
)


def _blank_preserving_newlines(match: re.Match[str]) -> str:
    return "\n" * match.group(0).count("\n")


def _extract_body_with_line_offset(tex: str) -> Tuple[str, int]:
    """Return document body (excluding preamble and bibliography blocks, preserving \\appendix) and 1-based start line."""
    clean = _strip_latex_comments(tex)
    begin_m = re.search(r"\\begin\{document\}", clean)
    start_idx = begin_m.end() if begin_m else 0
    start_line = clean[:start_idx].count("\n") + 1

    body = clean[start_idx:]
    end_m = re.search(r"\\end\{document\}", body)
    if end_m:
        body = body[: end_m.start()]
    # Blank out bibliography blocks in place so post-bibliography \appendix sections stay audited
    body = re.sub(
        r"\\begin\{thebibliography\}.*?\\end\{thebibliography\}",
        _blank_preserving_newlines,
        body,
        flags=re.S,
    )
    body = re.sub(r"\\bibliography\{[^}]*\}", _blank_preserving_newlines, body)
    return body, start_line


def _collect_labels_and_refs(clean_body: str) -> Dict[str, Any]:
    """Collect all \\label definitions and \\ref/\\eqref/\\autoref/\\cref usages."""
    label_counts: Dict[str, int] = {}
    for lbl in re.findall(r"\\label\{([^}]+)\}", clean_body):
        key = lbl.strip()
        if key:
            label_counts[key] = label_counts.get(key, 0) + 1

    refs: Set[str] = set()
    for grp in re.findall(
        r"\\(?:eq|page|auto|c|C)?ref\*?\{([^}]+)\}",
        clean_body,
    ):
        for item in grp.split(","):
            key = item.strip()
            if key:
                refs.add(key)

    defined = set(label_counts.keys())
    duplicates = sorted(k for k, cnt in label_counts.items() if cnt > 1)
    undefined_refs = sorted(refs - defined)
    math_thm_labels = sorted(
        k for k in defined if k.startswith(("eq:", "prop:", "thm:", "lem:", "cor:"))
    )
    unreferenced_math_thm = sorted(k for k in math_thm_labels if k not in refs)
    return {
        "defined_labels": sorted(defined),
        "duplicate_labels": duplicates,
        "undefined_refs": undefined_refs,
        "eq_labels": sorted(k for k in defined if k.startswith("eq:")),
        "math_thm_labels": math_thm_labels,
        "unreferenced_math_thm_labels": unreferenced_math_thm,
    }


def _count_theorem_and_proof_envs(clean_body: str) -> Dict[str, Any]:
    """Count formal theorem-like environments and accompanying proof blocks."""
    counts: Dict[str, int] = {}
    for env in _THEOREM_LIKE_ENVS:
        cnt = len(re.findall(rf"\\begin\{{{env}\*?\}}", clean_body))
        if cnt:
            counts[env] = cnt
    proof_count = len(re.findall(r"\\begin\{proof\}", clean_body))
    return {
        "theorem_like_counts": counts,
        "theorem_like_total": sum(counts.values()),
        "proof_count": proof_count,
    }


def _strip_non_prose_for_tone(clean_body: str) -> str:
    """Strip math, code, URLs, and LaTeX syntax arguments while preserving line numbers."""
    s = clean_body
    # 1. Strip display math and code environments
    for env in (
        "equation",
        "equation*",
        "align",
        "align*",
        "gather",
        "gather*",
        "mult" + "line",  # amsmath environment name
        "mult" + "line*",
        "eqnarray",
        "eqnarray*",
        "verbatim",
        "lstlisting",
        "minted",
    ):
        esc = re.escape(env)
        s = re.sub(
            rf"\\begin\{{{esc}\}}.*?\\end\{{{esc}\}}",
            _blank_preserving_newlines,
            s,
            flags=re.S,
        )
    # 2. Strip \[ ... \], $$ ... $$, \( ... \), and inline $ ... $ (respecting \$)
    s = re.sub(r"\\\[.*?\\\]", _blank_preserving_newlines, s, flags=re.S)
    s = re.sub(r"\$\$.*?\$\$", _blank_preserving_newlines, s, flags=re.S)
    s = re.sub(r"\\\(.*?\\\)", _blank_preserving_newlines, s, flags=re.S)
    s = re.sub(
        r"(?<!\\)\$(?:\\.|[^$\\])+\$",
        _blank_preserving_newlines,
        s,
        flags=re.S,
    )
    # 3. Strip inline \verb<delim>...<delim> spans before braced-command stripping
    s = re.sub(r"\\verb\*?([^\s])(?:(?!\1).)*\1", " ", s)
    # 4. Keep visible text of \href{url}{text} but drop raw URL
    s = re.sub(r"\\href\{[^}]*\}\{([^{}]*)\}", r"\1", s)
    # 5. Strip non-prose commands (URLs, code spans, labels/refs, cites, graphics, colors)
    for cmd_pat in (
        r"\\(?:url|code|texttt|label|(?:eq|page|auto|c|C)?ref\*?|"
        r"[Cc]ite(?:t|p|author|year|yearpar|alp|alt)?\*?(?:\[[^\]]*\])*|nocite|includegraphics(?:\[[^\]]*\])*)"
        r"\{[^}]*\}",
        r"\\(?:resizebox|scalebox)\{[^}]*\}\{[^}]*\}",
        r"\\(?:color|textcolor|rowcolor|cellcolor|columncolor)(?:\[[^\]]*\])?\{[^}]*\}",
        r"\\begin\{tabular\*?\}(?:\[[^\]]*\])?\{[^}]*\}",
        r"\\begin\{tabularx\}\{[^}]*\}\{[^}]*\}",
        r"\\multicolumn\{[^}]*\}\{[^}]*\}",
        r"\\!",
    ):
        s = re.sub(cmd_pat, _blank_preserving_newlines, s)
    # 5. Strip optional bracketed options on commands/environments (e.g., [colback=blue!10])
    s = re.sub(
        r"(\\(?:begin\{[^}]+\}|[a-zA-Z]+\*?))\[[^\]]*\]",
        lambda m: m.group(1) + ("\n" * m.group(0).count("\n")),
        s,
    )
    # 6. Strip LaTeX command tokens themselves (keep their prose brace content)
    s = re.sub(r"\\[a-zA-Z]+\*?", " ", s)
    return s


def audit_prose_and_math(
    tex_path: Path,
    *,
    require_proofs: bool = False,
    strict_tone: bool = False,
) -> Dict[str, Any]:
    """Audit scholarly prose tone and mathematical cross-reference/proof integrity."""
    tex_path = tex_path.resolve()
    if not tex_path.is_file():
        raise FileNotFoundError(f"TeX file not found: {tex_path}")
    tex = tex_path.read_text(encoding="utf-8")
    raw_body, start_line = _extract_body_with_line_offset(tex)
    clean_body = _strip_latex_comments(raw_body)

    label_info = _collect_labels_and_refs(clean_body)
    thm_info = _count_theorem_and_proof_envs(clean_body)

    prose_only = _strip_non_prose_for_tone(clean_body)
    exclamations: List[Dict[str, Any]] = []
    shouting_caps: List[Dict[str, Any]] = []
    hype_terms: List[Dict[str, Any]] = []

    for offset, line in enumerate(prose_only.splitlines()):
        lineno = start_line + offset
        stripped = line.strip()
        if not stripped:
            continue
        if "!" in stripped:
            exclamations.append({"line": lineno, "excerpt": stripped[:120]})
        for m in _SHOUTING_WORDS_RE.finditer(stripped):
            shouting_caps.append(
                {"line": lineno, "word": m.group(1), "excerpt": stripped[:120]}
            )
        for m in _HYPE_TERMS_RE.finditer(stripped):
            hype_terms.append(
                {"line": lineno, "term": m.group(1), "excerpt": stripped[:120]}
            )

    errors: List[str] = []
    warnings: List[str] = []

    if exclamations:
        errors.append(
            f"Found {len(exclamations)} exclamation mark(s) in scholarly prose "
            f"(lines {[x['line'] for x in exclamations[:10]]})."
        )
    if shouting_caps:
        errors.append(
            f"Found {len(shouting_caps)} ALL-CAPS shouting word(s) in prose "
            f"({[(x['line'], x['word']) for x in shouting_caps[:10]]})."
        )
    if label_info["duplicate_labels"]:
        errors.append(
            f"Duplicate \\label definitions: {label_info['duplicate_labels']}"
        )
    if label_info["undefined_refs"]:
        errors.append(
            f"Undefined \\ref/\\eqref targets: {label_info['undefined_refs']}"
        )

    unproved_gap = max(0, thm_info["theorem_like_total"] - thm_info["proof_count"])
    if unproved_gap > 0:
        msg = (
            f"Found {thm_info['theorem_like_total']} theorem-like statement(s) "
            f"but only {thm_info['proof_count']} proof environment(s)."
        )
        if require_proofs:
            errors.append(msg)
        else:
            warnings.append(msg)

    if label_info["unreferenced_math_thm_labels"]:
        warnings.append(
            f"Unreferenced equation/theorem label(s): {label_info['unreferenced_math_thm_labels']}"
        )

    if hype_terms:
        msg = (
            f"Found {len(hype_terms)} promotional/hype term(s) "
            f"({[(x['line'], x['term']) for x in hype_terms[:10]]})."
        )
        if strict_tone:
            errors.append(msg)
        else:
            warnings.append(msg)

    return {
        "passed": len(errors) == 0,
        "tex_file": str(tex_path),
        "exclamations": exclamations,
        "shouting_caps": shouting_caps,
        "hype_terms": hype_terms,
        **label_info,
        **thm_info,
        "error_count": len(errors),
        "warning_count": len(warnings),
        "errors": errors,
        "warnings": warnings,
    }


def check_editions_sync(tex_a: Path, tex_b: Path) -> Dict[str, Any]:
    """Verify citation, bibliography, abstract, math/proof, and PDF metadata parity across two TeX editions."""
    tex_a = tex_a.resolve()
    tex_b = tex_b.resolve()
    text_a = tex_a.read_text(encoding="utf-8")
    text_b = tex_b.read_text(encoding="utf-8")

    def_a, cite_a = _collect_defined_and_cited_keys(tex_a, text_a)
    def_b, cite_b = _collect_defined_and_cited_keys(tex_b, text_b)
    meta_a = _extract_hyperref_meta(text_a)
    meta_b = _extract_hyperref_meta(text_b)
    abs_a = _approx_latex_word_count(_extract_abstract_block(text_a))
    abs_b = _approx_latex_word_count(_extract_abstract_block(text_b))

    body_a = _strip_latex_comments(_extract_body_with_line_offset(text_a)[0])
    body_b = _strip_latex_comments(_extract_body_with_line_offset(text_b)[0])
    labels_a = _collect_labels_and_refs(body_a)
    labels_b = _collect_labels_and_refs(body_b)
    thm_a = _count_theorem_and_proof_envs(body_a)
    thm_b = _count_theorem_and_proof_envs(body_b)

    mismatches: List[str] = []
    if cite_a != cite_b:
        mismatches.append(
            f"Cited key mismatch: only_in_a={sorted(cite_a - cite_b)}, only_in_b={sorted(cite_b - cite_a)}"
        )
    if def_a != def_b:
        mismatches.append(
            f"Defined bibliography key mismatch: only_in_a={sorted(def_a - def_b)}, only_in_b={sorted(def_b - def_a)}"
        )
    if meta_a != meta_b:
        mismatches.append(f"PDF metadata mismatch: a={meta_a} vs b={meta_b}")
    if abs(abs_a - abs_b) > 10:
        mismatches.append(f"Abstract word count drift: a={abs_a}w vs b={abs_b}w")
    if set(labels_a["eq_labels"]) != set(labels_b["eq_labels"]):
        mismatches.append(
            f"Equation label mismatch: only_in_a={sorted(set(labels_a['eq_labels']) - set(labels_b['eq_labels']))}, "
            f"only_in_b={sorted(set(labels_b['eq_labels']) - set(labels_a['eq_labels']))}"
        )
    if thm_a["theorem_like_counts"] != thm_b["theorem_like_counts"]:
        mismatches.append(
            f"Theorem/proposition count mismatch: a={thm_a['theorem_like_counts']} vs b={thm_b['theorem_like_counts']}"
        )
    if thm_a["proof_count"] != thm_b["proof_count"]:
        mismatches.append(
            f"Proof count mismatch: a={thm_a['proof_count']} vs b={thm_b['proof_count']}"
        )

    return {
        "passed": len(mismatches) == 0,
        "tex_a": str(tex_a),
        "tex_b": str(tex_b),
        "cited_count_a": len(cite_a),
        "cited_count_b": len(cite_b),
        "defined_count_a": len(def_a),
        "defined_count_b": len(def_b),
        "abstract_words_a": abs_a,
        "abstract_words_b": abs_b,
        "eq_label_count_a": len(labels_a["eq_labels"]),
        "eq_label_count_b": len(labels_b["eq_labels"]),
        "theorem_like_counts_a": thm_a["theorem_like_counts"],
        "theorem_like_counts_b": thm_b["theorem_like_counts"],
        "proof_count_a": thm_a["proof_count"],
        "proof_count_b": thm_b["proof_count"],
        "meta_a": meta_a,
        "meta_b": meta_b,
        "mismatches": mismatches,
    }


def _atomic_write_text(dest: Path, text: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    target_mode = (dest.stat().st_mode & 0o777) if dest.exists() else 0o644
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{dest.name}.", suffix=".tmp", dir=str(dest.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.chmod(tmp_name, target_mode)
        os.replace(tmp_name, dest)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _write_optional_json(payload: Dict[str, Any], output_path: Optional[str]) -> None:
    if output_path:
        _atomic_write_text(Path(output_path), json.dumps(payload, indent=2) + "\n")


# ---------------------------------------------------------------------------
# Shared deterministic rounding & LaTeX table-verification helpers
# ---------------------------------------------------------------------------


def round_half_up(value: float, ndigits: int = 1) -> str:
    """Format a finite float using strict ROUND_HALF_UP (avoids Python banker's rounding drift)."""
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"round_half_up requires a finite number, got {value!r}")
    q = Decimal("1") if ndigits == 0 else Decimal("1." + "0" * ndigits)
    return str(Decimal(str(fval)).quantize(q, rounding=ROUND_HALF_UP))


def round_half_up_no_lead_zero(value: float, ndigits: int = 3) -> str:
    """Format a float with ROUND_HALF_UP and drop leading '0' for compact tables (e.g. .321)."""
    s = round_half_up(value, ndigits)
    return s[1:] if s.startswith("0.") else s


def round_half_up_signed(
    value: float, ndigits: int = 3, *, unicode_minus: bool = False
) -> str:
    """Format a signed float with explicit ``+``/``-`` prefix using strict ROUND_HALF_UP."""
    s = round_half_up(abs(float(value)), ndigits)
    minus = "\u2212" if unicode_minus else "-"
    return f"+{s}" if float(value) >= 0.0 else f"{minus}{s}"


def strip_tex_cell(cell: str, *, normalize_arrows: bool = False) -> str:
    """Strip common LaTeX formatting macros from a table cell while preserving numeric tokens."""
    s = cell.strip()
    for _ in range(4):
        s = re.sub(
            r"\\(?:textbf|mathbf|emph|textit|texttt|code|mathrm|best)\{([^{}]*)\}",
            r"\1",
            s,
        )
    s = (
        s.replace("\\,", " ")
        .replace("\\ ", " ")
        .replace("\\.", ".")
        .replace("\\_", "_")
        .replace("~", " ")
        .replace("$", "")
    )
    s = (
        s.replace("\\pm", "+/-")
        .replace("\\times", "x")
        .replace("\\%", "%")
        .replace("\\&", "&")
    )
    if normalize_arrows:
        s = s.replace("\\to", "->")
    s = s.replace("{=}", "=").replace("\\approx", "~").replace("\\le", "<=")
    s = re.sub(r"\\eqref\{[^}]+\}", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def expect_cell_token(cell: str, token: str, label: str, errors: List[str]) -> None:
    """Assert ``token`` appears with numeric/word boundaries inside LaTeX-stripped ``cell``."""
    cleaned = strip_tex_cell(cell, normalize_arrows=True)
    if not token:
        return
    if token[0].isdigit() or token[0] == ".":
        prefix = r"(?<![0-9.])"
    elif token[0].isalpha():
        prefix = r"(?<![A-Za-z0-9_])"
    else:
        prefix = ""
    if token[-1].isdigit():
        suffix = r"(?![0-9.])"
    elif token[-1].isalpha():
        suffix = r"(?![A-Za-z0-9_])"
    else:
        suffix = ""
    pat = prefix + re.escape(token) + suffix
    if not re.search(pat, cleaned):
        errors.append(f"{label}: expected '{token}' in '{cleaned}'")


def expect_cell_exact(cell: str, expected: str, label: str, errors: List[str]) -> None:
    """Assert the entire LaTeX-stripped table cell equals ``expected``."""
    cleaned = strip_tex_cell(cell, normalize_arrows=True)
    if cleaned != expected:
        errors.append(f"{label}: expected exact '{expected}', got '{cleaned}'")


def check_no_inverted_cis(obj: Any, path: str, errors: List[str]) -> None:
    """Recursively verify that every ``*_ci95`` 2-element interval obeys ``lo <= hi``."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k.endswith("_ci95") and isinstance(v, list) and len(v) == 2:
                if float(v[0]) > float(v[1]) + 1e-12:
                    errors.append(f"Inverted CI at {path}.{k}: {v}")
            check_no_inverted_cis(v, f"{path}.{k}", errors)
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            check_no_inverted_cis(item, f"{path}[{i}]", errors)


def _iter_tabular_blocks(tex: str) -> List[Tuple[str, str, int]]:
    """Find all tabular / tabular* / tabularx blocks with balanced column-spec braces."""
    blocks: List[Tuple[str, str, int]] = []
    pat = re.compile(r"\\begin\{(tabular\*?|tabularx)\}")
    pos = 0
    n = len(tex)
    while pos < n:
        m = pat.search(tex, pos)
        if not m:
            break
        env_name = m.group(1)
        idx = m.end()

        def _skip_ws(i: int) -> int:
            while i < n and tex[i].isspace():
                i += 1
            return i

        def _read_braced(i: int) -> Tuple[Optional[str], int]:
            i = _skip_ws(i)
            if i >= n or tex[i] != "{":
                return None, i
            depth = 1
            j = i + 1
            while j < n and depth > 0:
                if tex[j] == "{" and (j == 0 or tex[j - 1] != "\\"):
                    depth += 1
                elif tex[j] == "}" and (j == 0 or tex[j - 1] != "\\"):
                    depth -= 1
                j += 1
            return tex[i + 1 : j - 1], j

        # Skip width argument for tabular* / tabularx
        if env_name in ("tabular*", "tabularx"):
            _, idx = _read_braced(idx)
        # Skip optional placement [t]/[b]/[c]
        idx = _skip_ws(idx)
        if idx < n and tex[idx] == "[":
            end_b = tex.find("]", idx + 1)
            if end_b != -1:
                idx = end_b + 1
        spec, body_start = _read_braced(idx)
        if spec is None:
            pos = m.end()
            continue
        end_tag = f"\\end{{{env_name}}}"
        body_end = tex.find(end_tag, body_start)
        if body_end == -1:
            pos = body_start
            continue
        base_line = tex[:body_start].count("\n") + 1
        blocks.append((spec, tex[body_start:body_end], base_line))
        pos = body_end + len(end_tag)
    return blocks


def extract_table_rows(tex: str, label: str) -> List[List[str]]:
    """Extract cleaned data rows from the tabular inside the table matching ``label``."""
    for m in re.finditer(r"\\begin\{table\*?\}.*?\\end\{table\*?\}", tex, flags=re.S):
        block = m.group(0)
        if f"\\label{{{label}}}" in block:
            break
    else:
        raise ValueError(f"Table label {label!r} not found")
    tab_blocks = _iter_tabular_blocks(block)
    if not tab_blocks:
        raise ValueError(f"tabular not found in {label!r}")
    _spec, body, _base_line = tab_blocks[0]
    rows: List[List[str]] = []
    for raw_line in body.splitlines():
        line = re.sub(r"((?<!\\)(?:\\\\)*)%.*$", r"\1", raw_line).strip()
        if not line:
            continue
        if any(
            line.startswith(cmd)
            for cmd in (
                "\\toprule",
                "\\midrule",
                "\\bottomrule",
                "\\cmidrule",
                "\\multicolumn",
            )
        ):
            continue
        if "\\\\" not in line:
            continue
        line = line.split("\\\\")[0].strip()
        cells = [strip_tex_cell(c) for c in re.split(r"(?<!\\)&", line)]
        rows.append(cells)
    return rows


def find_table_row(rows: Sequence[List[str]], needle: str, col: int = 0) -> List[str]:
    """Return the unique row whose ``col`` contains ``needle``."""
    matches = [r for r in rows if col < len(r) and needle in r[col]]
    if len(matches) != 1:
        raise ValueError(
            f"Expected 1 row matching {needle!r} in col {col}, got {len(matches)}: "
            f"{[r[col] for r in matches if col < len(r)]}"
        )
    return matches[0]


def _count_tabular_spec_cols(spec: str) -> int:
    """Count effective columns in a LaTeX tabular column specification string."""
    # Remove @{...}, !{...}, >{...}, <{...} blocks and expand *{N}{...}
    s = spec
    for _ in range(4):
        s = re.sub(
            r"\*\{(\d+)\}\{([^{}]*)\}",
            lambda m: m.group(2) * int(m.group(1)),
            s,
        )
    out: List[str] = []
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch in "@!><":
            i += 1
            if i < n and s[i] == "{":
                depth = 1
                i += 1
                while i < n and depth > 0:
                    if s[i] == "{":
                        depth += 1
                    elif s[i] == "}":
                        depth -= 1
                    i += 1
            continue
        if ch in "pmb":
            # p{...}, m{...}, b{...} count as 1 column
            out.append(ch)
            i += 1
            if i < n and s[i] == "{":
                depth = 1
                i += 1
                while i < n and depth > 0:
                    if s[i] == "{":
                        depth += 1
                    elif s[i] == "}":
                        depth -= 1
                    i += 1
            continue
        if ch in "lcrXSc":
            out.append(ch)
        i += 1
    return len(out)


def check_tabular_column_specs(tex: str) -> List[Dict[str, Any]]:
    """Verify every non-multicolumn row inside every tabular matches its declared column count."""
    issues: List[Dict[str, Any]] = []
    for spec, body, base_line in _iter_tabular_blocks(tex):
        declared = _count_tabular_spec_cols(spec)
        for offset, raw_line in enumerate(body.splitlines()):
            line = raw_line.strip()
            if not line or line.startswith("%"):
                continue
            if any(
                line.startswith(cmd)
                for cmd in (
                    "\\toprule",
                    "\\midrule",
                    "\\bottomrule",
                    "\\cmidrule",
                    "\\hline",
                    "\\cline",
                )
            ):
                continue
            if "\\\\" not in line:
                continue
            row_text = re.sub(
                r"((?<!\\)(?:\\\\)*)%.*$", r"\1", line.split("\\\\")[0]
            ).strip()
            if not row_text:
                continue
            # Count effective cells honoring \multicolumn{k}{...}{...}
            raw_cells = re.split(r"(?<!\\)&", row_text)
            effective = 0
            for cell in raw_cells:
                mc = re.search(r"\\multicolumn\{(\d+)\}", cell)
                if mc:
                    effective += int(mc.group(1))
                else:
                    effective += 1
            if effective != declared:
                issues.append(
                    {
                        "line": base_line + offset,
                        "spec": spec,
                        "declared_cols": declared,
                        "row_cols": effective,
                        "excerpt": row_text[:100],
                    }
                )
    return issues


def check_unescaped_percent(tex: str) -> List[Dict[str, Any]]:
    """Detect likely unescaped '%' signs inside prose/table numbers or text (e.g. '42%')."""
    issues: List[Dict[str, Any]] = []
    for lineno, line in enumerate(tex.splitlines(), 1):
        stripped = line.lstrip()
        if stripped.startswith("%"):
            continue
        # Ignore percent-encoded URLs inside \url{...} or \href{...}{...}
        scrubbed = re.sub(r"\\url\{[^}]*\}", "", line)
        scrubbed = re.sub(r"\\href\{[^}]*\}", "", scrubbed)
        m_pct = re.search(r"(?<!\\)(?:\\\\)*%", scrubbed)
        if not m_pct:
            continue
        pct_pos = m_pct.end() - 1
        before = scrubbed[:pct_pos]
        if before == "" or before.endswith((" ", "\t", "{", "}", "\\")):
            continue
        if re.search(r"[0-9A-Za-z)]$", before):
            issues.append({"line": lineno, "excerpt": line.strip()[:120]})
    return issues


# ---------------------------------------------------------------------------
# Reusable Title, Style, Governance & Hygiene Auditor
# ---------------------------------------------------------------------------

_TITLE_HYPE_RE = re.compile(
    r"\b("
    r"novel|sota|state-of-the-art|revolutionary|groundbreaking|breakthrough|"
    r"game-changing|paradigm-shifting|unprecedented|simple\s+and\s+effective"
    r")\b",
    flags=re.IGNORECASE,
)
_SCRATCH_LEAK_PATTERNS = (
    ("run_9of10_peer_review", "internal peer-review script name"),
    ("remediation_v2_results", "internal peer-review JSON name"),
    ("file:///Users/", "machine-local file:// link"),
    ("/Users/", "machine-local macOS absolute path"),
    ("/home/", "machine-local Linux absolute path"),
)
_DRAFT_PLACEHOLDER_RE = re.compile(r"\b(TODO|FIXME|TBD|XXX)\b")
_GOVERNANCE_CHECKS = (
    (
        "limitations_or_discussion",
        re.compile(r"\\section\{[^}]*(?:Discussion|Limitation)", re.I),
    ),
    ("code_availability", re.compile(r"Code\s+Availability", re.I)),
    ("data_availability", re.compile(r"Data\s+Availability", re.I)),
    (
        "ethics_statement",
        re.compile(
            r"(?:Animal\s+)?Ethics|Institutional\s+Animal|Broader\s+Impact", re.I
        ),
    ),
    (
        "funding_and_competing_interests",
        re.compile(r"Funding|Competing\s+Interests", re.I),
    ),
)


def _extract_balanced_command(tex: str, cmd: str) -> str:
    """Extract the brace-balanced argument of a LaTeX macro like ``\\title{...}``."""
    span = _find_balanced_command_span(tex, cmd)
    if span is None:
        return ""
    return tex[span[0] : span[1]].strip()


def _find_balanced_command_span(tex: str, cmd: str) -> Optional[Tuple[int, int]]:
    """Return ``(arg_start, arg_end)`` inside braces for ``\\cmd{...}``, or None."""
    m = re.search(rf"\\{re.escape(cmd)}\*?\s*\{{", tex)
    if not m:
        return None
    i = m.end()
    depth = 1
    n = len(tex)
    while i < n and depth > 0:
        ch = tex[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        i += 1
    return (m.end(), i - 1) if depth == 0 else None


def _replace_balanced_command(
    tex: str, cmd: str, replacement_arg: str
) -> Tuple[str, bool]:
    """Replace the brace-balanced argument of the first ``\\cmd{...}`` occurrence."""
    span = _find_balanced_command_span(tex, cmd)
    if span is None:
        return tex, False
    return tex[: span[0]] + replacement_arg + tex[span[1] :], True


def _clean_latex_title(raw_title: str) -> str:
    """Normalize a LaTeX ``\\title`` argument into plain single-line text."""
    clean_title = re.sub(r"\\vspace\{[^}]*\}", " ", raw_title)
    clean_title = clean_title.replace("\\\\", " ")
    for _ in range(3):
        clean_title = re.sub(
            r"\\(?:textbf|emph|textit|texttt|Large|large|LARGE)\{([^{}]*)\}",
            r" \1 ",
            clean_title,
        )
    clean_title = re.sub(r"\\[a-zA-Z]+\*?", " ", clean_title)
    clean_title = re.sub(r"[{}$~]", " ", clean_title)
    return re.sub(r"\s+", " ", clean_title).strip()


def _default_short_title(title: str, max_chars: int = 64) -> str:
    """Derive a concise <=64-char running header from a full paper title."""
    clean = re.sub(r"\s+", " ", title).strip()
    if len(clean) <= max_chars:
        return clean
    if ":" in clean:
        lead, sub = [p.strip() for p in clean.split(":", 1)]
        for sep in (" for ", " via ", " with ", " using ", " in ", " on "):
            if sep in sub:
                cand = f"{lead}: {sub.split(sep, 1)[0].strip()}"
                if len(cand) <= max_chars:
                    return cand
        if len(lead) <= max_chars:
            return lead
    words = clean.split()
    out: List[str] = []
    for w in words:
        cand = " ".join(out + [w])
        if len(cand) > max_chars:
            break
        out.append(w)
    return " ".join(out) or clean[:max_chars].rstrip()


def _replace_hyperref_field(tex: str, field: str, value: str) -> Tuple[str, bool]:
    """Replace ``field={...}`` inside ``\\hypersetup`` or ``\\usepackage[...]{hyperref}``."""
    pat = re.compile(rf"(\b{re.escape(field)}\s*=\s*\{{)[^{{}}]*(\}})")
    new_tex, count = pat.subn(
        lambda m: f"{m.group(1)}{value}{m.group(2)}", tex, count=1
    )
    return new_tex, count > 0


def check_title_parity(
    paper_dir: Path,
    *,
    max_short_title_chars: int = 64,
) -> Dict[str, Any]:
    """Verify title parity across journal .tex, arXiv main.tex, submission checklist, and .md."""
    paper_dir = paper_dir.resolve()
    layout = _discover_paper_layout(paper_dir)
    surfaces: Dict[str, str] = {}
    short_titles: Dict[str, str] = {}

    journal_tex = layout["journal_tex"]
    if journal_tex and journal_tex.is_file():
        j_txt = journal_tex.read_text(encoding="utf-8")
        j_title = _clean_latex_title(_extract_balanced_command(j_txt, "title"))
        if j_title:
            surfaces["journal_title"] = j_title
        j_pdf = (_extract_hyperref_meta(j_txt).get("pdftitle") or "").strip()
        if j_pdf:
            surfaces["journal_pdftitle"] = j_pdf
        m_hdr = re.search(r"\\fancyhead\[[^\]]*\]\{", j_txt)
        if m_hdr:
            # Extract balanced content of \fancyhead[C]{...}
            i = m_hdr.end()
            depth = 1
            while i < len(j_txt) and depth > 0:
                if j_txt[i] == "\\" and i + 1 < len(j_txt):
                    i += 2
                    continue
                if j_txt[i] == "{":
                    depth += 1
                elif j_txt[i] == "}":
                    depth -= 1
                i += 1
            if depth == 0:
                hdr_raw = j_txt[m_hdr.end() : i - 1]
                hdr_clean = re.sub(r"\\color\{[^}]*\}", " ", hdr_raw)
                hdr_clean = _clean_latex_title(hdr_clean)
                if hdr_clean:
                    short_titles["journal_header"] = hdr_clean
        comp_md = journal_tex.with_suffix(".md")
        if comp_md.is_file():
            for ln in comp_md.read_text(
                encoding="utf-8", errors="replace"
            ).splitlines():
                if ln.startswith("# "):
                    surfaces["companion_md_h1"] = ln[2:].strip()
                    break

    arxiv_tex = layout["arxiv_tex"]
    if arxiv_tex and arxiv_tex.is_file():
        a_txt = arxiv_tex.read_text(encoding="utf-8")
        a_title = _clean_latex_title(_extract_balanced_command(a_txt, "title"))
        if a_title:
            surfaces["arxiv_title"] = a_title
        a_pdf = (_extract_hyperref_meta(a_txt).get("pdftitle") or "").strip()
        if a_pdf:
            surfaces["arxiv_pdftitle"] = a_pdf
        a_short = _clean_latex_title(_extract_balanced_command(a_txt, "shorttitle"))
        if a_short:
            short_titles["arxiv_shorttitle"] = a_short
        checklist_md = arxiv_tex.parent / "ARXIV_SUBMISSION.md"
        if checklist_md.is_file():
            c_txt = checklist_md.read_text(encoding="utf-8", errors="replace")
            for ln in c_txt.splitlines():
                if ln.startswith("# arXiv Submission Checklist:"):
                    surfaces["arxiv_checklist_h1"] = ln.split(":", 1)[1].strip()
                m_t = re.match(r"^-\s+\*\*Title:\*\*\s+`([^`]+)`", ln.strip())
                if m_t:
                    surfaces["arxiv_checklist_title"] = m_t.group(1).strip()

    canonical = (
        surfaces.get("journal_title")
        or surfaces.get("arxiv_title")
        or next(iter(surfaces.values()), "")
    )
    mismatches: List[str] = []
    if not canonical:
        mismatches.append("No manuscript title found across paper directory surfaces.")
    else:
        for key, val in surfaces.items():
            if val != canonical:
                mismatches.append(f"Title mismatch in {key}: {val!r} != {canonical!r}")
    for key, val in short_titles.items():
        if len(val) > max_short_title_chars:
            mismatches.append(
                f"Running header {key} ({len(val)} chars) exceeds {max_short_title_chars} chars."
            )
    if (
        "journal_header" in short_titles
        and "arxiv_shorttitle" in short_titles
        and short_titles["journal_header"] != short_titles["arxiv_shorttitle"]
    ):
        mismatches.append(
            f"Running header mismatch: journal={short_titles['journal_header']!r} "
            f"!= arxiv={short_titles['arxiv_shorttitle']!r}"
        )

    return {
        "passed": len(mismatches) == 0,
        "paper_dir": str(paper_dir),
        "canonical_title": canonical,
        "surfaces": surfaces,
        "short_titles": short_titles,
        "mismatches": mismatches,
    }


def set_paper_title(
    paper_dir: Path,
    title: str,
    *,
    short_title: Optional[str] = None,
    journal_line_break_before: Optional[str] = None,
    strict_title: bool = True,
) -> Dict[str, Any]:
    """Atomically update a manuscript's title across journal, arXiv, checklist, and Markdown."""
    paper_dir = paper_dir.resolve()
    clean_title = re.sub(r"\s+", " ", title).strip()
    if not clean_title:
        raise ValueError("Title cannot be empty.")
    resolved_short = (
        re.sub(r"\s+", " ", short_title).strip()
        if short_title
        else _default_short_title(clean_title)
    )
    if len(resolved_short) > 64:
        raise ValueError(
            f"short_title ({len(resolved_short)} chars) exceeds 64-char running-header limit."
        )

    layout = _discover_paper_layout(paper_dir)
    updated_files: List[str] = []

    journal_tex = layout["journal_tex"]
    if journal_tex and journal_tex.is_file():
        j_txt = journal_tex.read_text(encoding="utf-8")
        j_body_title = clean_title
        if (
            journal_line_break_before
            and f" {journal_line_break_before}" in j_body_title
        ):
            j_body_title = j_body_title.replace(
                f" {journal_line_break_before}",
                f"\\\\{journal_line_break_before}",
                1,
            )
        old_raw = _extract_balanced_command(j_txt, "title")
        if "\\textbf{" in old_raw:
            m_pre = re.match(r"^(.*\\textbf\{)", old_raw, flags=re.S)
            m_suf = re.search(r"(\}(?:\\vspace\{[^}]*\})?)\s*$", old_raw, flags=re.S)
            if m_pre and m_suf:
                new_title_arg = f"{m_pre.group(1)}{j_body_title}{m_suf.group(1)}"
            else:
                new_title_arg = j_body_title
        else:
            new_title_arg = j_body_title
        j_txt, _ = _replace_balanced_command(j_txt, "title", new_title_arg)
        j_txt, _ = _replace_hyperref_field(j_txt, "pdftitle", clean_title)
        j_txt = re.sub(
            r"(\\fancyhead\[C\]\{(?:\\[A-Za-z]+(?:\{[^}]*\})?\s*)+)[^{}]*(\})",
            lambda m: f"{m.group(1)}{resolved_short}{m.group(2)}",
            j_txt,
            count=1,
        )
        _atomic_write_text(journal_tex, j_txt)
        updated_files.append(str(journal_tex))

        comp_md = journal_tex.with_suffix(".md")
        if comp_md.is_file():
            md_txt = comp_md.read_text(encoding="utf-8")
            new_md, cnt = re.subn(
                r"^# .+$", f"# {clean_title}", md_txt, count=1, flags=re.M
            )
            if cnt:
                _atomic_write_text(comp_md, new_md)
                updated_files.append(str(comp_md))

    arxiv_tex = layout["arxiv_tex"]
    if arxiv_tex and arxiv_tex.is_file():
        a_txt = arxiv_tex.read_text(encoding="utf-8")
        a_txt, _ = _replace_balanced_command(a_txt, "title", clean_title)
        a_txt, _ = _replace_balanced_command(a_txt, "shorttitle", resolved_short)
        a_txt, _ = _replace_hyperref_field(a_txt, "pdftitle", clean_title)
        _atomic_write_text(arxiv_tex, a_txt)
        updated_files.append(str(arxiv_tex))

        checklist_md = arxiv_tex.parent / "ARXIV_SUBMISSION.md"
        if checklist_md.is_file():
            c_txt = checklist_md.read_text(encoding="utf-8")
            c_txt = re.sub(
                r"^# arXiv Submission Checklist:.*$",
                f"# arXiv Submission Checklist: {clean_title}",
                c_txt,
                count=1,
                flags=re.M,
            )
            c_txt = re.sub(
                r"^(-\s+\*\*Title:\*\*\s+)`[^`]+`",
                lambda m: f"{m.group(1)}`{clean_title}`",
                c_txt,
                count=1,
                flags=re.M,
            )
            _atomic_write_text(checklist_md, c_txt)
            updated_files.append(str(checklist_md))

    parity = check_title_parity(paper_dir)
    primary = journal_tex or arxiv_tex
    style_rep = (
        audit_title_and_style(primary, strict_title=strict_title)
        if primary and primary.is_file()
        else {"passed": True, "errors": [], "warnings": []}
    )
    return {
        "passed": parity["passed"] and style_rep["passed"],
        "title": clean_title,
        "short_title": resolved_short,
        "updated_files": updated_files,
        "parity": parity,
        "style": style_rep,
    }


_TELEGRAPHIC_PROSE_PATTERNS: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\buncond\.", re.I), "telegraphic 'uncond.' (write 'unconditional')"),
    (re.compile(r"\bTemp\.(?:\s|\\)"), "telegraphic 'Temp.' (write 'temporal')"),
    (re.compile(r"\b0-Lbl\b"), "telegraphic '0-Lbl' (write 'zero-label')"),
    (re.compile(r"(?<!\w)w/\s"), "telegraphic 'w/' (write 'with')"),
    (
        re.compile(r"\bapprox\.(?:\s|\\)", re.I),
        "telegraphic 'approx.' (write 'approximately')",
    ),
    (re.compile(r"\bunlab\.", re.I), "telegraphic 'unlab.' (write 'unlabeled')"),
)


def _strip_floats_and_non_narrative(body: str) -> str:
    """Remove tables, figures, algorithms, equations, and metadata blocks while preserving exact line numbers."""
    s = body
    for env in (
        "table",
        "table*",
        "figure",
        "figure*",
        "algorithm",
        "algorithm*",
        "tabular",
        "tabular*",
        "tabularx",
        "abstract",
    ):
        esc = re.escape(env)
        s = re.sub(
            rf"\\begin\{{{esc}\}}.*?\\end\{{{esc}\}}",
            _blank_preserving_newlines,
            s,
            flags=re.S,
        )
    s = re.sub(
        r"\\(?:section|subsection|subsubsection|paragraph)\*?(?:\[[^\]]*\])?\{[^}]*\}",
        lambda m: "\x00PARA\x00" + ("\n" * m.group(0).count("\n")),
        s,
    )
    s = re.sub(r"\\item(?:\[[^\]]*\])?", "\x00PARA\x00", s)
    s = re.sub(
        r"\\(?:begin|end)\{(?:enumerate|itemize|description)\}(?:\[[^\]]*\])?",
        lambda m: "\x00PARA\x00" + ("\n" * m.group(0).count("\n")),
        s,
    )
    s = re.sub(
        r"\\bibliography\{[^}]*\}|\\bibliographystyle\{[^}]*\}",
        _blank_preserving_newlines,
        s,
    )
    return _strip_non_prose_for_tone(s)


def audit_readability(
    tex_path: Path,
    *,
    max_paragraph_words: int = 240,
    max_sentence_words: int = 75,
    max_semicolons_per_sentence: int = 3,
    strict: bool = False,
) -> Dict[str, Any]:
    """Audit narrative readability: wall-of-text paragraphs, marathon sentences, and telegraphic shorthand."""
    tex_path = tex_path.resolve()
    if not tex_path.is_file():
        raise FileNotFoundError(f"TeX file not found: {tex_path}")
    raw = tex_path.read_text(encoding="utf-8")
    body, body_offset = _extract_body_with_line_offset(raw)
    clean_body = _strip_latex_comments(body)
    prose = _strip_floats_and_non_narrative(clean_body)

    # Split into paragraphs preserving exact 1-based line numbers
    paragraphs: List[Tuple[int, str]] = []
    buf: List[str] = []
    start_line = body_offset
    for rel_idx, line in enumerate(prose.splitlines()):
        cur_line = body_offset + rel_idx
        if "\x00PARA\x00" in line:
            parts = line.split("\x00PARA\x00")
            head = parts[0].strip()
            if head:
                if not buf:
                    start_line = cur_line
                buf.append(head)
            if buf:
                paragraphs.append((start_line, " ".join(buf)))
                buf = []
            for seg in parts[1:-1]:
                seg_s = seg.strip()
                if seg_s:
                    paragraphs.append((cur_line, seg_s))
            tail = parts[-1].strip()
            if tail:
                start_line = cur_line
                buf.append(tail)
            continue
        stripped = line.strip()
        if not stripped:
            if buf:
                paragraphs.append((start_line, " ".join(buf)))
                buf = []
        else:
            if not buf:
                start_line = cur_line
            buf.append(stripped)
    if buf:
        paragraphs.append((start_line, " ".join(buf)))

    para_lengths: List[int] = []
    long_paragraphs: List[Dict[str, Any]] = []
    sent_lengths: List[int] = []
    long_sentences: List[Dict[str, Any]] = []
    semicolon_sentences: List[Dict[str, Any]] = []
    telegraphic_hits: List[Dict[str, Any]] = []

    abbrev_guard = re.compile(
        r"\b(e\.g|i\.e|et al|vs|Fig|Figs|Eq|Eqs|Tab|Sec|No|Dr|Prof|Ref)\."
    )
    for ln, para in paragraphs:
        clean_p = re.sub(r"[{}`~]", " ", para)
        clean_p = re.sub(r"\s+", " ", clean_p).strip()
        words = [w for w in clean_p.split() if re.search(r"[A-Za-z0-9]", w)]
        if len(words) < 8:
            continue
        para_lengths.append(len(words))
        if len(words) > max_paragraph_words:
            long_paragraphs.append(
                {"line": ln, "words": len(words), "excerpt": clean_p[:110]}
            )

        for pat, desc in _TELEGRAPHIC_PROSE_PATTERNS:
            for m in pat.finditer(clean_p):
                telegraphic_hits.append(
                    {
                        "line": ln,
                        "token": m.group(0).strip(),
                        "reason": desc,
                        "excerpt": clean_p[max(0, m.start() - 25) : m.end() + 25],
                    }
                )

        # Sentence segmentation with common scholarly abbreviation protection
        protected = abbrev_guard.sub(r"\1<DOT>", clean_p)
        protected = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", protected)
        for raw_sent in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(])", protected):
            sent = raw_sent.replace("<DOT>", ".").strip()
            s_words = [w for w in sent.split() if re.search(r"[A-Za-z0-9]", w)]
            if len(s_words) < 4:
                continue
            sent_lengths.append(len(s_words))
            if len(s_words) > max_sentence_words:
                long_sentences.append(
                    {"line": ln, "words": len(s_words), "excerpt": sent[:110]}
                )
            semi_cnt = sent.count(";")
            if semi_cnt > max_semicolons_per_sentence:
                semicolon_sentences.append(
                    {"line": ln, "semicolons": semi_cnt, "excerpt": sent[:110]}
                )

    def _median(vals: List[int]) -> float:
        if not vals:
            return 0.0
        s_vals = sorted(vals)
        mid = len(s_vals) // 2
        if len(s_vals) % 2:
            return float(s_vals[mid])
        return round((s_vals[mid - 1] + s_vals[mid]) / 2.0, 1)

    errors: List[str] = []
    warnings: List[str] = []
    bucket = errors if strict else warnings

    if long_paragraphs:
        bucket.append(
            f"Found {len(long_paragraphs)} wall-of-text paragraph(s) > {max_paragraph_words} words "
            f"(lines {[x['line'] for x in long_paragraphs[:8]]})."
        )
    if long_sentences:
        bucket.append(
            f"Found {len(long_sentences)} marathon sentence(s) > {max_sentence_words} words "
            f"(lines {[x['line'] for x in long_sentences[:8]]})."
        )
    if semicolon_sentences:
        bucket.append(
            f"Found {len(semicolon_sentences)} sentence(s) with > {max_semicolons_per_sentence} semicolons "
            f"(lines {[x['line'] for x in semicolon_sentences[:8]]})."
        )
    if telegraphic_hits:
        bucket.append(
            f"Found {len(telegraphic_hits)} telegraphic shorthand token(s) in prose: "
            f"{[(x['line'], x['token']) for x in telegraphic_hits[:8]]}."
        )

    return {
        "passed": len(errors) == 0,
        "tex_file": str(tex_path),
        "paragraph_count": len(para_lengths),
        "median_paragraph_words": _median(para_lengths),
        "max_paragraph_words": max(para_lengths) if para_lengths else 0,
        "sentence_count": len(sent_lengths),
        "median_sentence_words": _median(sent_lengths),
        "max_sentence_words": max(sent_lengths) if sent_lengths else 0,
        "long_paragraphs": long_paragraphs,
        "long_sentences": long_sentences,
        "semicolon_sentences": semicolon_sentences,
        "telegraphic_hits": telegraphic_hits,
        "error_count": len(errors),
        "warning_count": len(warnings),
        "errors": errors,
        "warnings": warnings,
    }


def audit_title_and_style(
    tex_path: Path,
    *,
    min_title_words: int = 5,
    max_title_words: int = 24,
    max_title_chars: int = 190,
    strict_title: bool = False,
    forbid_today: bool = True,
    require_governance: bool = False,
    check_companion_md: bool = True,
    forbidden_terms: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Audit title quality, author/date macros, table/percent hygiene, governance, and leaks."""
    tex_path = tex_path.resolve()
    if not tex_path.is_file():
        raise FileNotFoundError(f"TeX file not found: {tex_path}")
    tex = tex_path.read_text(encoding="utf-8")

    raw_title = _extract_balanced_command(tex, "title")
    if not raw_title:
        raw_title = _extract_hyperref_meta(tex).get("pdftitle") or ""
    clean_title = _clean_latex_title(raw_title)
    title_words = [w for w in re.split(r"\s+", clean_title) if w]
    title_word_count = len(title_words)
    title_char_count = len(clean_title)
    title_hype = [m.group(1) for m in _TITLE_HYPE_RE.finditer(clean_title)]

    # Check \author single-backslash line-break footgun (breaks Page 1 centering!)
    raw_author = _extract_balanced_command(tex, "author")
    single_backslash_author = bool(re.search(r"(?<!\\)\\[ \t]*\n", raw_author))

    # Check volatile \date{\today}
    raw_date = _extract_balanced_command(tex, "date")
    uses_date_today = bool(re.search(r"\\today\b", raw_date))

    unescaped_percents = check_unescaped_percent(tex)
    tabular_mismatches = check_tabular_column_specs(tex)

    # Governance checklist
    governance: Dict[str, bool] = {
        name: bool(pat.search(tex)) for name, pat in _GOVERNANCE_CHECKS
    }
    missing_governance = [k for k, ok in governance.items() if not ok]

    # Scratch / internal / path leak scan on .tex and optional companion .md
    leak_hits: List[Dict[str, Any]] = []
    scan_files: List[Path] = [tex_path]
    if check_companion_md:
        cand_md = tex_path.with_suffix(".md")
        if cand_md.is_file():
            scan_files.append(cand_md)
    extra_forbidden = list(forbidden_terms or [])
    for sf in scan_files:
        text = sf.read_text(encoding="utf-8", errors="replace")
        for lineno, line in enumerate(text.splitlines(), 1):
            for needle, reason in _SCRATCH_LEAK_PATTERNS:
                if needle in line:
                    leak_hits.append(
                        {
                            "file": sf.name,
                            "line": lineno,
                            "reason": reason,
                            "token": needle,
                        }
                    )
            if not line.lstrip().startswith("%"):
                for dm in _DRAFT_PLACEHOLDER_RE.finditer(line):
                    leak_hits.append(
                        {
                            "file": sf.name,
                            "line": lineno,
                            "reason": "draft placeholder",
                            "token": dm.group(1),
                        }
                    )
            for term in extra_forbidden:
                if term and term in line:
                    leak_hits.append(
                        {
                            "file": sf.name,
                            "line": lineno,
                            "reason": "forbidden term",
                            "token": term,
                        }
                    )

    errors: List[str] = []
    warnings: List[str] = []

    if not clean_title:
        errors.append("Missing or empty \\title{...} command.")
    else:
        if title_word_count < min_title_words or title_word_count > max_title_words:
            msg = (
                f"Title word count ({title_word_count}) outside recommended "
                f"[{min_title_words}, {max_title_words}] range."
            )
            (errors if strict_title else warnings).append(msg)
        if title_char_count > max_title_chars:
            msg = (
                f"Title character count ({title_char_count}) exceeds {max_title_chars}."
            )
            (errors if strict_title else warnings).append(msg)
        if title_hype:
            msg = f"Promotional/generic title term(s): {title_hype}."
            (errors if strict_title else warnings).append(msg)

    if single_backslash_author:
        errors.append(
            "Single backslash '\\' at end of line inside \\author{...}; use '\\\\' for line breaks."
        )
    if uses_date_today:
        msg = "Found volatile \\date{\\today}; prefer \\date{} for reproducible builds."
        (errors if forbid_today else warnings).append(msg)
    if unescaped_percents:
        errors.append(
            f"Found {len(unescaped_percents)} likely unescaped '%' sign(s) "
            f"(lines {[x['line'] for x in unescaped_percents[:10]]})."
        )
    if tabular_mismatches:
        errors.append(
            f"Found {len(tabular_mismatches)} tabular column-spec mismatch(es) "
            f"(lines {[x['line'] for x in tabular_mismatches[:10]]})."
        )
    if leak_hits:
        errors.append(
            f"Found {len(leak_hits)} hygiene/path/placeholder leak(s): "
            f"{[(x['file'], x['line'], x['token']) for x in leak_hits[:10]]}"
        )
    if missing_governance:
        msg = f"Missing recommended governance/discussion section(s): {missing_governance}."
        (errors if require_governance else warnings).append(msg)

    return {
        "passed": len(errors) == 0,
        "tex_file": str(tex_path),
        "title": clean_title,
        "title_word_count": title_word_count,
        "title_char_count": title_char_count,
        "title_hype_terms": title_hype,
        "single_backslash_author": single_backslash_author,
        "uses_date_today": uses_date_today,
        "unescaped_percents": unescaped_percents,
        "tabular_mismatches": tabular_mismatches,
        "governance": governance,
        "missing_governance": missing_governance,
        "leak_hits": leak_hits,
        "error_count": len(errors),
        "warning_count": len(warnings),
        "errors": errors,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Deterministic Dual-Edition Sync (2-column Journal -> 1-column arXiv)
# ---------------------------------------------------------------------------


def sync_journal_to_arxiv(
    journal_tex: Path,
    arxiv_tex: Path,
    *,
    copy_bib: bool = True,
    copy_figures: bool = True,
    fix_date_today: bool = True,
) -> Dict[str, Any]:
    """Deterministically sync document body, bibliography, and PDF figures to arXiv edition."""
    journal_tex = journal_tex.resolve()
    arxiv_tex = arxiv_tex.resolve()
    if not journal_tex.is_file():
        raise FileNotFoundError(f"Journal TeX not found: {journal_tex}")
    if not arxiv_tex.is_file():
        raise FileNotFoundError(f"arXiv TeX not found: {arxiv_tex}")

    src = journal_tex.read_text(encoding="utf-8")
    dst = arxiv_tex.read_text(encoding="utf-8")

    m_body = re.search(r"(\\begin\{abstract\}.*)", src, flags=re.S)
    if not m_body:
        raise ValueError(f"Could not locate \\begin{{abstract}} in {journal_tex}")
    m_pre = re.search(r"^(.*?\\maketitle\s*\n)", dst, flags=re.S)
    if not m_pre:
        raise ValueError(f"Could not locate \\maketitle in {arxiv_tex}")

    preamble = m_pre.group(1)
    if fix_date_today:
        preamble = re.sub(r"\\date\{\\today\}", r"\\date{}", preamble)

    body = m_body.group(1)
    body = re.sub(
        r"\\begin\{abstract\}\n\\vspace\{-[^}]+\}\n",
        lambda _m: "\\begin{abstract}\n",
        body,
    )
    body = re.sub(
        r"\\begin\{(figure|table)\*?\}(?:\[[^\]]*\])?",
        r"\\begin{\1}[tbp]",
        body,
    )
    body = body.replace("\\end{figure*}", "\\end{figure}")
    body = body.replace("\\end{table*}", "\\end{table}")
    body = body.replace("\\textwidth", "\\linewidth")
    body = body.replace("\\columnwidth", "\\linewidth")

    merged = preamble.rstrip() + "\n\n" + body
    _atomic_write_text(arxiv_tex, merged)

    copied_bib: Optional[str] = None
    if copy_bib:
        bib_names: List[str] = []
        for grp in re.findall(r"\\bibliography\{([^}]+)\}", _strip_latex_comments(src)):
            for stem in grp.split(","):
                s = stem.strip()
                if s:
                    bib_names.append(s if s.endswith(".bib") else f"{s}.bib")
        if not bib_names:
            bib_names = ["references.bib"]
        for bname in bib_names:
            src_bib = journal_tex.parent / bname
            dst_bib = arxiv_tex.parent / bname
            if src_bib.is_file():
                shutil.copy2(src_bib, dst_bib)
                copied_bib = dst_bib.name

    copied_figs: List[str] = []
    if copy_figures:
        src_figs = journal_tex.parent / "figures"
        dst_figs = arxiv_tex.parent / "figures"
        if src_figs.is_dir():
            dst_figs.mkdir(parents=True, exist_ok=True)
            expected_names: Set[str] = set()
            for pdf_fig in sorted(src_figs.glob("*.pdf")):
                shutil.copy2(pdf_fig, dst_figs / pdf_fig.name)
                copied_figs.append(pdf_fig.name)
                expected_names.add(pdf_fig.name)
            # Prune stale orphan PDFs in arxiv/figures/ removed from journal figures/
            for stale_pdf in sorted(dst_figs.glob("*.pdf")):
                if stale_pdf.name not in expected_names:
                    stale_pdf.unlink()

    sync_report = check_editions_sync(journal_tex, arxiv_tex)
    return {
        "passed": sync_report["passed"],
        "journal_tex": str(journal_tex),
        "arxiv_tex": str(arxiv_tex),
        "copied_bib": copied_bib,
        "copied_figures": copied_figs,
        "sync_report": sync_report,
    }


# ---------------------------------------------------------------------------
# Reusable Print-Scale & SHA-256 Figure Asset Auditor
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_figures_print_scale(
    figures_dir: Path,
    *,
    arxiv_figures_dir: Optional[Path] = None,
    max_file_mb: float = 6.0,
    min_printed_pt: float = 5.4,
    journal_width_in: float = 6.875 * 0.96,
    arxiv_width_in: float = 6.5 * 0.96,
) -> Dict[str, Any]:
    """Audit PDF figures for file-size limits, arXiv SHA-256 parity, and print-scale fonts."""
    figures_dir = figures_dir.resolve()
    if not figures_dir.is_dir():
        raise FileNotFoundError(f"Figures directory not found: {figures_dir}")

    pdfs = sorted(figures_dir.glob("*.pdf"))
    try:
        import pymupdf  # type: ignore[import-not-found]
    except Exception:
        try:
            import fitz as pymupdf  # type: ignore[import-not-found]
        except Exception:
            pymupdf = None

    records: List[Dict[str, Any]] = []
    errors: List[str] = []
    warnings: List[str] = []

    for pdf in pdfs:
        size_mb = pdf.stat().st_size / (1024.0 * 1024.0)
        sha = _sha256_file(pdf)
        rec: Dict[str, Any] = {
            "name": pdf.name,
            "size_mb": round(size_mb, 3),
            "sha256": sha[:16],
        }
        if size_mb > max_file_mb:
            errors.append(
                f"{pdf.name}: size {size_mb:.2f} MB exceeds {max_file_mb:.1f} MB limit."
            )

        if arxiv_figures_dir is not None:
            arxiv_pdf = arxiv_figures_dir.resolve() / pdf.name
            if not arxiv_pdf.is_file():
                rec["arxiv_synced"] = False
                errors.append(f"{pdf.name}: missing in {arxiv_figures_dir}")
            else:
                synced = _sha256_file(arxiv_pdf) == sha
                rec["arxiv_synced"] = synced
                if not synced:
                    errors.append(f"{pdf.name}: SHA-256 mismatch vs {arxiv_pdf}")

        if pymupdf is not None:
            try:
                doc = pymupdf.open(pdf)
            except Exception as exc:
                errors.append(f"{pdf.name}: unreadable PDF ({exc})")
                records.append(rec)
                continue
            try:
                if len(doc) == 0:
                    errors.append(f"{pdf.name}: PDF has 0 pages.")
                    records.append(rec)
                    continue
                page = doc[0]
                width_in = float(page.rect.width) / 72.0
                height_in = float(page.rect.height) / 72.0
                sizes: List[float] = []
                for blk in page.get_text("dict").get("blocks", []):
                    for ln in blk.get("lines", []):
                        for sp in ln.get("spans", []):
                            if str(sp.get("text", "")).strip():
                                sizes.append(float(sp["size"]))
                rec["width_in"] = round(width_in, 2)
                rec["height_in"] = round(height_in, 2)
                if sizes and width_in > 0:
                    j_scale = min(1.0, journal_width_in / width_in)
                    a_scale = min(1.0, arxiv_width_in / width_in)
                    min_native = min(sizes)
                    med_native = statistics.median(sizes)
                    rec["min_printed_journal_pt"] = round(min_native * j_scale, 2)
                    rec["med_printed_journal_pt"] = round(med_native * j_scale, 2)
                    rec["min_printed_arxiv_pt"] = round(min_native * a_scale, 2)
                    rec["med_printed_arxiv_pt"] = round(med_native * a_scale, 2)
                    if rec["min_printed_arxiv_pt"] < min_printed_pt:
                        warnings.append(
                            f"{pdf.name}: min printed arXiv font {rec['min_printed_arxiv_pt']} pt "
                            f"< {min_printed_pt} pt (width={width_in:.2f} in)"
                        )
            finally:
                doc.close()
        records.append(rec)

    if arxiv_figures_dir is not None and arxiv_figures_dir.resolve().is_dir():
        src_names = {p.name for p in pdfs}
        for orphan in sorted(arxiv_figures_dir.resolve().glob("*.pdf")):
            if orphan.name not in src_names:
                errors.append(
                    f"{orphan.name}: orphan figure in {arxiv_figures_dir} not in {figures_dir}"
                )

    if not pdfs:
        errors.append(f"No PDF figures found in {figures_dir}")

    return {
        "passed": len(errors) == 0,
        "figures_dir": str(figures_dir),
        "arxiv_figures_dir": str(arxiv_figures_dir.resolve())
        if arxiv_figures_dir
        else None,
        "pdf_count": len(pdfs),
        "pymupdf_available": pymupdf is not None,
        "figures": records,
        "error_count": len(errors),
        "warning_count": len(warnings),
        "errors": errors,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Longitudinal Across-Time Manuscript Quality & Peer-Review Regression Ledger
# ---------------------------------------------------------------------------


def _git_head_short(cwd: Path = REPO_ROOT) -> str:
    """Resolve short HEAD commit hash using pure-Python .git fallback when git CLI is unavailable."""
    git_dir = cwd / ".git"
    head_file = git_dir / "HEAD"
    try:
        if head_file.is_file():
            head_txt = head_file.read_text(encoding="utf-8").strip()
            if head_txt.startswith("ref:"):
                ref_path = git_dir / head_txt.split(":", 1)[1].strip()
                if ref_path.is_file():
                    sha = ref_path.read_text(encoding="utf-8").strip()
                    if sha:
                        return sha[:8]
                packed = git_dir / "packed-refs"
                ref_name = head_txt.split(":", 1)[1].strip()
                if packed.is_file():
                    for line in packed.read_text(encoding="utf-8").splitlines():
                        if not line or line.startswith("#") or line.startswith("^"):
                            continue
                        parts = line.split()
                        if len(parts) == 2 and parts[1] == ref_name:
                            return parts[0][:8]
            elif len(head_txt) >= 7:
                return head_txt[:8]
    except Exception:
        pass
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except Exception:
        pass
    return "unknown"


def _discover_paper_layout(paper_dir: Path) -> Dict[str, Optional[Path]]:
    """Locate journal .tex, arXiv main.tex, references.bib, and figure directories."""
    paper_dir = paper_dir.resolve()
    slug = paper_dir.name
    journal_tex: Optional[Path] = paper_dir / f"{slug}.tex"
    if not journal_tex.is_file():
        top_texs = sorted(p for p in paper_dir.glob("*.tex"))
        journal_tex = top_texs[0] if top_texs else None

    arxiv_tex: Optional[Path] = paper_dir / "arxiv" / "main.tex"
    if not arxiv_tex.is_file():
        arxiv_tex = None

    figs_dir: Optional[Path] = paper_dir / "figures"
    if not figs_dir.is_dir():
        figs_dir = None

    arxiv_figs_dir: Optional[Path] = paper_dir / "arxiv" / "figures"
    if not arxiv_figs_dir.is_dir():
        arxiv_figs_dir = None

    return {
        "journal_tex": journal_tex,
        "arxiv_tex": arxiv_tex,
        "figures_dir": figs_dir,
        "arxiv_figures_dir": arxiv_figs_dir,
    }


def evaluate_review_progression(history: Dict[str, Any]) -> Dict[str, Any]:
    """Check longitudinal multi-expert review progression for score/P0 regressions."""
    rounds: List[Dict[str, Any]] = list(history.get("review_rounds", []))
    regressions: List[str] = []
    means: List[float] = []
    for idx, rnd in enumerate(rounds):
        scores = rnd.get("scores", {})
        if scores:
            mean_val = round(sum(float(v) for v in scores.values()) / len(scores), 2)
        else:
            mean_val = float(rnd.get("panel_mean", 0.0))
        means.append(mean_val)
        if idx > 0:
            prev = rounds[idx - 1]
            prev_mean = means[idx - 1]
            if mean_val + 1e-6 < prev_mean:
                regressions.append(
                    f"Review panel mean regressed from {prev_mean:.2f} ({prev.get('round_id')}) "
                    f"to {mean_val:.2f} ({rnd.get('round_id')})."
                )
            prev_p0 = int(prev.get("p0_open", 0))
            curr_p0 = int(rnd.get("p0_open", 0))
            if curr_p0 > prev_p0:
                regressions.append(
                    f"Open P0 defects increased from {prev_p0} ({prev.get('round_id')}) "
                    f"to {curr_p0} ({rnd.get('round_id')})."
                )
    return {
        "passed": len(regressions) == 0,
        "round_count": len(rounds),
        "panel_means": means,
        "latest_mean": means[-1] if means else None,
        "total_gain": round(means[-1] - means[0], 2) if len(means) >= 2 else 0.0,
        "regressions": regressions,
    }


def record_review_round(
    paper_dir: Path,
    *,
    round_id: str,
    scores: Dict[str, float],
    decision: str,
    p0_open: int = 0,
    p1_open: int = 0,
    p2_open: int = 0,
    notes: str = "",
    history_path: Optional[Path] = None,
    date_str: Optional[str] = None,
) -> Dict[str, Any]:
    """Append a structured multi-expert peer-review round to paper_quality_history.json."""
    paper_dir = paper_dir.resolve()
    hist_file = (
        history_path.resolve()
        if history_path is not None
        else paper_dir / "paper_quality_history.json"
    )
    if hist_file.is_file():
        history = json.loads(hist_file.read_text(encoding="utf-8"))
    else:
        history = {
            "schema_version": 1,
            "paper_slug": paper_dir.name,
            "review_rounds": [],
            "snapshots": [],
        }

    if not scores:
        raise ValueError("scores must contain at least one expert rating")
    panel_mean = round(sum(float(v) for v in scores.values()) / len(scores), 2)
    entry = {
        "round_id": round_id,
        "date": date_str or datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "git_rev": _git_head_short(),
        "expert_count": len(scores),
        "scores": {k: float(v) for k, v in scores.items()},
        "panel_mean": panel_mean,
        "p0_open": int(p0_open),
        "p1_open": int(p1_open),
        "p2_open": int(p2_open),
        "decision": decision,
        "notes": notes,
    }
    rounds = [
        r for r in history.get("review_rounds", []) if r.get("round_id") != round_id
    ]
    rounds.append(entry)
    history["review_rounds"] = rounds
    _atomic_write_text(hist_file, json.dumps(history, indent=2) + "\n")
    prog = evaluate_review_progression(history)
    return {
        "history_file": str(hist_file),
        "recorded_round": entry,
        "progression": prog,
    }


def snapshot_manuscript_quality(
    paper_dir: Path,
    *,
    history_path: Optional[Path] = None,
    label: Optional[str] = None,
    record: bool = False,
    check_regression: bool = True,
    compile_pdf: bool = False,
    require_ascii_primary: bool = False,
    require_proofs: bool = False,
    strict_tone: bool = True,
    max_abstract_words: int = 200,
    forbid_today: bool = True,
    forbidden_terms: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Run all manuscript gates and compare against historical snapshots to prevent regressions."""
    paper_dir = paper_dir.resolve()
    layout = _discover_paper_layout(paper_dir)
    primary_tex = layout["journal_tex"] or layout["arxiv_tex"]
    if primary_tex is None:
        raise FileNotFoundError(f"No .tex manuscript found inside {paper_dir}")

    audit_primary = audit_manuscript(
        primary_tex,
        max_abstract_words=max_abstract_words,
        require_ascii=require_ascii_primary or (primary_tex == layout["arxiv_tex"]),
        compile_pdf=compile_pdf,
    )
    prose_primary = audit_prose_and_math(
        primary_tex,
        require_proofs=require_proofs,
        strict_tone=strict_tone,
    )
    style_primary = audit_title_and_style(
        primary_tex,
        forbid_today=forbid_today,
        forbidden_terms=forbidden_terms,
    )

    bib_candidates = [
        primary_tex.parent / "references.bib",
        *(
            [layout["arxiv_tex"].parent / "references.bib"]
            if layout["arxiv_tex"] is not None
            else []
        ),
    ]
    bib_cand = next((p for p in bib_candidates if p.is_file()), None)
    if bib_cand is not None:
        cite_report = audit_citations(bib_cand)
    else:
        cite_report = {
            "passed": True,
            "source": str(primary_tex),
            "entry_count": audit_primary["bib_defined_count"],
            "error_count": 0,
            "warning_count": 0,
            "errors": [],
            "warnings": [],
            "entries": [],
        }

    audit_arxiv = None
    style_arxiv = None
    sync_report = None
    if layout["journal_tex"] is not None and layout["arxiv_tex"] is not None:
        audit_arxiv = audit_manuscript(
            layout["arxiv_tex"],
            max_abstract_words=max_abstract_words,
            require_ascii=True,
            compile_pdf=compile_pdf,
        )
        style_arxiv = audit_title_and_style(
            layout["arxiv_tex"],
            forbid_today=forbid_today,
            check_companion_md=False,
            forbidden_terms=forbidden_terms,
        )
        sync_report = check_editions_sync(layout["journal_tex"], layout["arxiv_tex"])

    fig_report = None
    if layout["figures_dir"] is not None:
        fig_report = audit_figures_print_scale(
            layout["figures_dir"],
            arxiv_figures_dir=layout["arxiv_figures_dir"],
        )

    gates = {
        "audit_primary": audit_primary["passed"],
        "audit_citations": cite_report["passed"],
        "audit_prose_math": prose_primary["passed"],
        "audit_title_style": style_primary["passed"],
        "audit_arxiv": audit_arxiv["passed"] if audit_arxiv is not None else True,
        "style_arxiv": style_arxiv["passed"] if style_arxiv is not None else True,
        "edition_sync": sync_report["passed"] if sync_report is not None else True,
        "audit_figures": fig_report["passed"] if fig_report is not None else True,
    }
    metrics = {
        "abstract_words": audit_primary["abstract_approx_words"],
        "bib_cited": audit_primary["bib_cited_count"],
        "bib_defined": audit_primary["bib_defined_count"],
        "citation_errors": cite_report["error_count"],
        "citation_warnings": cite_report["warning_count"],
        "prose_errors": prose_primary["error_count"],
        "prose_warnings": prose_primary["warning_count"],
        "style_errors": style_primary["error_count"]
        + (style_arxiv["error_count"] if style_arxiv else 0),
        "unescaped_percents": len(style_primary["unescaped_percents"])
        + (len(style_arxiv["unescaped_percents"]) if style_arxiv else 0),
        "tabular_mismatches": len(style_primary["tabular_mismatches"])
        + (len(style_arxiv["tabular_mismatches"]) if style_arxiv else 0),
        "leak_hits": len(style_primary["leak_hits"])
        + (len(style_arxiv["leak_hits"]) if style_arxiv else 0),
        "non_ascii_files": len(audit_primary["non_ascii_files"])
        + (len(audit_arxiv["non_ascii_files"]) if audit_arxiv else 0),
        "figure_pdfs": fig_report["pdf_count"] if fig_report else 0,
        "figure_errors": fig_report["error_count"] if fig_report else 0,
        **(
            {"journal_pages": int(audit_primary["compile"]["pages"])}
            if isinstance(audit_primary.get("compile"), dict)
            and audit_primary["compile"].get("pages") is not None
            and layout["journal_tex"] is not None
            else {}
        ),
        **(
            {"arxiv_pages": int(audit_arxiv["compile"]["pages"])}
            if audit_arxiv is not None
            and isinstance(audit_arxiv.get("compile"), dict)
            and audit_arxiv["compile"].get("pages") is not None
            else {}
        ),
    }

    hist_file = (
        history_path.resolve()
        if history_path is not None
        else paper_dir / "paper_quality_history.json"
    )
    history: Dict[str, Any] = (
        json.loads(hist_file.read_text(encoding="utf-8"))
        if hist_file.is_file()
        else {
            "schema_version": 1,
            "paper_slug": paper_dir.name,
            "review_rounds": [],
            "snapshots": [],
        }
    )

    regressions: List[str] = []
    if check_regression:
        rev_prog = evaluate_review_progression(history)
        regressions.extend(rev_prog["regressions"])
        prev_snaps = history.get("snapshots", [])
        if prev_snaps:
            prev = prev_snaps[-1]
            prev_gates = prev.get("gates", {})
            for gname, prev_ok in prev_gates.items():
                if prev_ok and not gates.get(gname, False):
                    regressions.append(
                        f"Gate {gname!r} regressed from PASS ({prev.get('label')}) to FAIL."
                    )
            prev_metrics = prev.get("metrics", {})
            for mkey in (
                "citation_errors",
                "prose_errors",
                "style_errors",
                "unescaped_percents",
                "tabular_mismatches",
                "leak_hits",
                "non_ascii_files",
                "figure_errors",
            ):
                if mkey in prev_metrics and metrics[mkey] > int(prev_metrics[mkey]):
                    regressions.append(
                        f"Metric {mkey!r} regressed from {prev_metrics[mkey]} to {metrics[mkey]}."
                    )

    snap = {
        "label": label or datetime.now(timezone.utc).strftime("snap-%Y%m%dT%H%M%SZ"),
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_rev": _git_head_short(),
        "title": style_primary["title"],
        "gates": gates,
        "metrics": metrics,
    }
    if record:
        snaps = [
            s for s in history.get("snapshots", []) if s.get("label") != snap["label"]
        ]
        snaps.append(snap)
        history["snapshots"] = snaps
        _atomic_write_text(hist_file, json.dumps(history, indent=2) + "\n")

    all_gates_passed = all(gates.values())
    return {
        "passed": all_gates_passed and len(regressions) == 0,
        "paper_dir": str(paper_dir),
        "history_file": str(hist_file),
        "snapshot": snap,
        "all_gates_passed": all_gates_passed,
        "regressions": regressions,
        "review_progression": evaluate_review_progression(history),
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Annolid research manuscript audit, visual sheet, and arXiv packaging CLI."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_audit = sub.add_parser(
        "audit", help="Audit a LaTeX manuscript for publication/arXiv readiness."
    )
    p_audit.add_argument("tex_path", type=Path, help="Path to main .tex file.")
    p_audit.add_argument("--max-abstract-words", type=int, default=200)
    p_audit.add_argument("--require-ascii", action="store_true")
    p_audit.add_argument(
        "--compile",
        action="store_true",
        help="Compile with pdflatex in an isolated temp dir.",
    )
    p_audit.add_argument(
        "--output", type=str, default=None, help="Optional JSON report path."
    )

    p_sheets = sub.add_parser(
        "render-sheets", help="Render PDF pages into compact PNG contact sheets."
    )
    p_sheets.add_argument("pdf_path", type=Path, help="Path to compiled PDF.")
    p_sheets.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Directory for output sheet_*.png files.",
    )
    p_sheets.add_argument("--dpi", type=int, default=130)
    p_sheets.add_argument("--cols", type=int, default=2)
    p_sheets.add_argument("--rows", type=int, default=2)
    p_sheets.add_argument("--output", type=str, default=None)

    p_init = sub.add_parser(
        "init-arxiv",
        help="Initialize a clean arXiv submission directory from template.",
    )
    p_init.add_argument("target_dir", type=Path)
    p_init.add_argument("--title", required=True)
    p_init.add_argument("--subtitle", default="")
    p_init.add_argument("--author", required=True)
    p_init.add_argument("--affiliation", required=True)
    p_init.add_argument("--email", required=True)
    p_init.add_argument("--figures-dir", type=Path, default=None)
    p_init.add_argument("--output", type=str, default=None)

    p_pkg = sub.add_parser(
        "package-arxiv",
        help="Compile, package, and clean-room verify an arXiv .tar.gz.",
    )
    p_pkg.add_argument("arxiv_dir", type=Path)
    p_pkg.add_argument(
        "--output", type=Path, required=True, help="Output .tar.gz path."
    )
    p_pkg.add_argument("--tex-file", default="main.tex")
    p_pkg.add_argument("--skip-cleanroom", action="store_true")
    p_pkg.add_argument("--report-json", type=str, default=None)

    p_cite = sub.add_parser(
        "audit-citations",
        help="Audit .bib/.tex citations for hallucination red flags and export search queries.",
    )
    p_cite.add_argument("source_path", type=Path, help="Path to .bib or .tex file.")
    p_cite.add_argument(
        "--output", type=str, default=None, help="Optional JSON checklist path."
    )

    p_pm = sub.add_parser(
        "audit-prose-math",
        help="Audit scholarly prose tone (!, ALL-CAPS, hype) and mathematical labels/proofs.",
    )
    p_pm.add_argument("tex_path", type=Path, help="Path to .tex manuscript.")
    p_pm.add_argument(
        "--require-proofs",
        action="store_true",
        help="Fail if theorem/proposition/lemma/corollary count exceeds proof count.",
    )
    p_pm.add_argument(
        "--strict-tone",
        action="store_true",
        help="Treat promotional/hype terms as hard errors instead of warnings.",
    )
    p_pm.add_argument("--output", type=str, default=None)

    p_sync = sub.add_parser(
        "check-sync",
        help="Verify citation-key, bib-key, abstract, math/proof, and metadata parity across two TeX editions.",
    )
    p_sync.add_argument("tex_a", type=Path)
    p_sync.add_argument("tex_b", type=Path)
    p_sync.add_argument("--output", type=str, default=None)

    p_ts = sub.add_parser(
        "audit-title-style",
        help="Audit title quality/length/hype, author line breaks, date, unescaped %, tabular specs, governance, and leaks.",
    )
    p_ts.add_argument("tex_path", type=Path)
    p_ts.add_argument("--min-title-words", type=int, default=5)
    p_ts.add_argument("--max-title-words", type=int, default=24)
    p_ts.add_argument("--max-title-chars", type=int, default=190)
    p_ts.add_argument("--strict-title", action="store_true")
    p_ts.add_argument("--allow-today", action="store_true")
    p_ts.add_argument("--require-governance", action="store_true")
    p_ts.add_argument("--no-companion-md", action="store_true")
    p_ts.add_argument("--forbidden-term", action="append", default=[])
    p_ts.add_argument("--output", type=str, default=None)

    p_sa = sub.add_parser(
        "sync-arxiv",
        help="Deterministically sync body, references.bib, and PDF figures from 2-col journal .tex to 1-col arXiv main.tex.",
    )
    p_sa.add_argument("journal_tex", type=Path)
    p_sa.add_argument("arxiv_tex", type=Path)
    p_sa.add_argument("--no-copy-bib", action="store_true")
    p_sa.add_argument("--no-copy-figures", action="store_true")
    p_sa.add_argument("--output", type=str, default=None)

    p_fig = sub.add_parser(
        "audit-figures",
        help="Audit PDF figures for <=6 MB size, SHA-256 sync with arxiv/figures/, and print-scale font floors.",
    )
    p_fig.add_argument("figures_dir", type=Path)
    p_fig.add_argument("--arxiv-figures-dir", type=Path, default=None)
    p_fig.add_argument("--max-file-mb", type=float, default=6.0)
    p_fig.add_argument("--min-printed-pt", type=float, default=5.4)
    p_fig.add_argument("--output", type=str, default=None)

    p_snap = sub.add_parser(
        "snapshot",
        help="Run full manuscript gates, check regressions against paper_quality_history.json, and optionally record snapshot.",
    )
    p_snap.add_argument("paper_dir", type=Path)
    p_snap.add_argument("--history", type=Path, default=None)
    p_snap.add_argument("--label", type=str, default=None)
    p_snap.add_argument("--record", action="store_true")
    p_snap.add_argument("--no-regression-check", action="store_true")
    p_snap.add_argument("--compile", action="store_true")
    p_snap.add_argument("--require-ascii-primary", action="store_true")
    p_snap.add_argument("--require-proofs", action="store_true")
    p_snap.add_argument("--soft-tone", action="store_true")
    p_snap.add_argument("--max-abstract-words", type=int, default=200)
    p_snap.add_argument("--allow-today", action="store_true")
    p_snap.add_argument("--forbidden-term", action="append", default=[])
    p_snap.add_argument("--output", type=str, default=None)

    p_rev = sub.add_parser(
        "record-review",
        help="Record a structured multi-expert peer-review round in paper_quality_history.json.",
    )
    p_rev.add_argument("paper_dir", type=Path)
    p_rev.add_argument("--round-id", required=True)
    p_rev.add_argument(
        "--scores-json",
        required=True,
        help="JSON dict mapping expert roles to numeric scores out of 10.",
    )
    p_rev.add_argument("--decision", required=True)
    p_rev.add_argument("--p0-open", type=int, default=0)
    p_rev.add_argument("--p1-open", type=int, default=0)
    p_rev.add_argument("--p2-open", type=int, default=0)
    p_rev.add_argument("--notes", default="")
    p_rev.add_argument("--date", default=None)
    p_rev.add_argument("--history", type=Path, default=None)
    p_rev.add_argument("--output", type=str, default=None)

    p_st = sub.add_parser(
        "set-title",
        help="Atomically update a manuscript title across journal .tex, arXiv main.tex, checklist, and companion .md.",
    )
    p_st.add_argument("paper_dir", type=Path)
    p_st.add_argument("--title", required=True)
    p_st.add_argument("--short-title", default=None)
    p_st.add_argument(
        "--journal-break-before",
        default=None,
        help="Optional phrase before which to insert a LaTeX line break (\\\\) in the 2-column journal title.",
    )
    p_st.add_argument("--no-strict-title", action="store_true")
    p_st.add_argument("--output", type=str, default=None)

    p_read = sub.add_parser(
        "audit-readability",
        help="Audit narrative prose readability (wall-of-text paragraphs, marathon sentences, semicolon piles, telegraphic shorthand) and optional cross-file title parity.",
    )
    p_read.add_argument("tex_path", type=Path)
    p_read.add_argument("--max-paragraph-words", type=int, default=240)
    p_read.add_argument("--max-sentence-words", type=int, default=75)
    p_read.add_argument("--max-semicolons", type=int, default=3)
    p_read.add_argument("--strict", action="store_true")
    p_read.add_argument("--check-title-parity", action="store_true")
    p_read.add_argument("--output", type=str, default=None)

    args = parser.parse_args(argv)
    try:
        if args.command == "audit":
            res = audit_manuscript(
                args.tex_path,
                max_abstract_words=args.max_abstract_words,
                require_ascii=args.require_ascii,
                compile_pdf=args.compile,
            )
            _write_optional_json(res, args.output)
            status = "PASS" if res["passed"] else "FAIL"
            print(
                f"[{status}] {Path(res['tex_file']).name}: "
                f"abs~{res['abstract_approx_words']}w (cites={res['abstract_citations']}), "
                f"bib={res['bib_cited_count']}/{res['bib_defined_count']} "
                f"(uncited={len(res['bib_uncited'])}, missing={len(res['bib_missing'])}), "
                f"non_ascii_files={len(res['non_ascii_files'])}, "
                f"path_leaks={len(res['local_path_leaks'])}"
            )
            if res["compile"] is not None:
                c = res["compile"]
                print(
                    f"  compile: {c['pages']} pages, warnings={c['warning_count']}, "
                    f"overfull={c['overfull_count']}, bib_warnings={len(c['bibtex_warnings'])}"
                )
            for fail in res["failures"]:
                print(f"  FAIL: {fail}", file=sys.stderr)
            return 0 if res["passed"] else 1

        if args.command == "render-sheets":
            res = render_contact_sheets(
                args.pdf_path,
                args.out_dir,
                dpi=args.dpi,
                cols=args.cols,
                rows=args.rows,
            )
            _write_optional_json(res, args.output)
            print(
                f"Rendered {res['total_pages']} pages into {len(res['sheets'])} sheet(s): "
                + ", ".join(res["sheets"])
            )
            return 0

        if args.command == "init-arxiv":
            res = init_arxiv_scaffold(
                args.target_dir,
                title=args.title,
                subtitle=args.subtitle,
                author=args.author,
                affiliation=args.affiliation,
                email=args.email,
                figures_dir=args.figures_dir,
            )
            _write_optional_json(res, args.output)
            print(
                f"Initialized arXiv scaffold at {res['target_dir']} "
                f"({len(res['copied_figures'])} PDF figure(s) copied)."
            )
            return 0

        if args.command == "package-arxiv":
            res = package_arxiv_tarball(
                args.arxiv_dir,
                args.output,
                tex_filename=args.tex_file,
                cleanroom_verify=not args.skip_cleanroom,
            )
            _write_optional_json(res, args.report_json)
            status = "PASS" if res["passed"] else "FAIL"
            pages = res["local_build"]["pages"]
            cr_pages = (
                res["cleanroom_autotex"]["pages"]
                if res["cleanroom_autotex"] is not None
                else "skipped"
            )
            print(
                f"[{status}] Packaged {res['tarball']} ({res['tarball_bytes']:,} bytes, "
                f"{len(res['members'])} files, local={pages}p, cleanroom={cr_pages}p)"
            )
            return 0 if res["passed"] else 1

        if args.command == "audit-citations":
            res = audit_citations(args.source_path)
            _write_optional_json(res, args.output)
            status = "PASS" if res["passed"] else "FAIL"
            print(
                f"[{status}] {Path(res['source']).name}: {res['entry_count']} entries, "
                f"errors={res['error_count']}, warnings={res['warning_count']}"
            )
            for err in res["errors"]:
                print(f"  ERROR: {err}", file=sys.stderr)
            for warn in res["warnings"]:
                print(f"  WARN: {warn}", file=sys.stderr)
            return 0 if res["passed"] else 1

        if args.command == "audit-prose-math":
            res = audit_prose_and_math(
                args.tex_path,
                require_proofs=args.require_proofs,
                strict_tone=args.strict_tone,
            )
            _write_optional_json(res, args.output)
            status = "PASS" if res["passed"] else "FAIL"
            print(
                f"[{status}] {Path(res['tex_file']).name}: "
                f"thms={res['theorem_like_total']}, proofs={res['proof_count']}, "
                f"eq_labels={len(res['eq_labels'])}, "
                f"exclamations={len(res['exclamations'])}, "
                f"shouting={len(res['shouting_caps'])}, "
                f"hype={len(res['hype_terms'])}, "
                f"errors={res['error_count']}, warnings={res['warning_count']}"
            )
            for err in res["errors"]:
                print(f"  ERROR: {err}", file=sys.stderr)
            for warn in res["warnings"]:
                print(f"  WARN: {warn}", file=sys.stderr)
            return 0 if res["passed"] else 1

        if args.command == "check-sync":
            res = check_editions_sync(args.tex_a, args.tex_b)
            _write_optional_json(res, args.output)
            status = "PASS" if res["passed"] else "FAIL"
            print(
                f"[{status}] Sync {Path(res['tex_a']).name} <-> {Path(res['tex_b']).name}: "
                f"cited={res['cited_count_a']}/{res['cited_count_b']}, "
                f"defined={res['defined_count_a']}/{res['defined_count_b']}, "
                f"abs={res['abstract_words_a']}w/{res['abstract_words_b']}w, "
                f"eqs={res['eq_label_count_a']}/{res['eq_label_count_b']}, "
                f"proofs={res['proof_count_a']}/{res['proof_count_b']}"
            )
            for mismatch in res["mismatches"]:
                print(f"  MISMATCH: {mismatch}", file=sys.stderr)
            return 0 if res["passed"] else 1

        if args.command == "audit-title-style":
            res = audit_title_and_style(
                args.tex_path,
                min_title_words=args.min_title_words,
                max_title_words=args.max_title_words,
                max_title_chars=args.max_title_chars,
                strict_title=args.strict_title,
                forbid_today=not args.allow_today,
                require_governance=args.require_governance,
                check_companion_md=not args.no_companion_md,
                forbidden_terms=args.forbidden_term,
            )
            _write_optional_json(res, args.output)
            status = "PASS" if res["passed"] else "FAIL"
            print(
                f"[{status}] {Path(res['tex_file']).name}: "
                f"title={res['title_word_count']}w/{res['title_char_count']}c, "
                f"unescaped_%={len(res['unescaped_percents'])}, "
                f"tab_mismatch={len(res['tabular_mismatches'])}, "
                f"leaks={len(res['leak_hits'])}, "
                f"errors={res['error_count']}, warnings={res['warning_count']}"
            )
            for err in res["errors"]:
                print(f"  ERROR: {err}", file=sys.stderr)
            for warn in res["warnings"]:
                print(f"  WARN: {warn}", file=sys.stderr)
            return 0 if res["passed"] else 1

        if args.command == "sync-arxiv":
            res = sync_journal_to_arxiv(
                args.journal_tex,
                args.arxiv_tex,
                copy_bib=not args.no_copy_bib,
                copy_figures=not args.no_copy_figures,
            )
            _write_optional_json(res, args.output)
            status = "PASS" if res["passed"] else "FAIL"
            print(
                f"[{status}] Synced {Path(res['journal_tex']).name} -> {Path(res['arxiv_tex']).name}: "
                f"bib={res['copied_bib']}, figures={len(res['copied_figures'])}"
            )
            for mismatch in res["sync_report"]["mismatches"]:
                print(f"  MISMATCH: {mismatch}", file=sys.stderr)
            return 0 if res["passed"] else 1

        if args.command == "audit-figures":
            res = audit_figures_print_scale(
                args.figures_dir,
                arxiv_figures_dir=args.arxiv_figures_dir,
                max_file_mb=args.max_file_mb,
                min_printed_pt=args.min_printed_pt,
            )
            _write_optional_json(res, args.output)
            status = "PASS" if res["passed"] else "FAIL"
            print(
                f"[{status}] {res['pdf_count']} PDF figure(s) in {Path(res['figures_dir']).name}: "
                f"errors={res['error_count']}, warnings={res['warning_count']}"
            )
            for err in res["errors"]:
                print(f"  ERROR: {err}", file=sys.stderr)
            for warn in res["warnings"]:
                print(f"  WARN: {warn}", file=sys.stderr)
            return 0 if res["passed"] else 1

        if args.command == "snapshot":
            res = snapshot_manuscript_quality(
                args.paper_dir,
                history_path=args.history,
                label=args.label,
                record=args.record,
                check_regression=not args.no_regression_check,
                compile_pdf=args.compile,
                require_ascii_primary=args.require_ascii_primary,
                require_proofs=args.require_proofs,
                strict_tone=not args.soft_tone,
                max_abstract_words=args.max_abstract_words,
                forbid_today=not args.allow_today,
                forbidden_terms=args.forbidden_term,
            )
            _write_optional_json(res, args.output)
            status = "PASS" if res["passed"] else "FAIL"
            snap = res["snapshot"]
            prog = res["review_progression"]
            print(
                f"[{status}] Snapshot {snap['label']} ({Path(res['paper_dir']).name}): "
                f"gates={sum(snap['gates'].values())}/{len(snap['gates'])}, "
                f"regressions={len(res['regressions'])}, "
                f"review_rounds={prog['round_count']} (latest={prog['latest_mean']})"
            )
            for reg in res["regressions"]:
                print(f"  REGRESSION: {reg}", file=sys.stderr)
            return 0 if res["passed"] else 1

        if args.command == "record-review":
            parsed_scores = json.loads(args.scores_json)
            res = record_review_round(
                args.paper_dir,
                round_id=args.round_id,
                scores=parsed_scores,
                decision=args.decision,
                p0_open=args.p0_open,
                p1_open=args.p1_open,
                p2_open=args.p2_open,
                notes=args.notes,
                history_path=args.history,
                date_str=args.date,
            )
            _write_optional_json(res, args.output)
            rnd = res["recorded_round"]
            prog = res["progression"]
            status = "PASS" if prog["passed"] else "FAIL"
            print(
                f"[{status}] Recorded {rnd['round_id']}: mean={rnd['panel_mean']}/10 "
                f"({rnd['expert_count']} experts, P0={rnd['p0_open']}, decision={rnd['decision']})"
            )
            return 0 if prog["passed"] else 1

        if args.command == "set-title":
            res = set_paper_title(
                args.paper_dir,
                args.title,
                short_title=args.short_title,
                journal_line_break_before=args.journal_break_before,
                strict_title=not args.no_strict_title,
            )
            _write_optional_json(res, args.output)
            status = "PASS" if res["passed"] else "FAIL"
            print(
                f"[{status}] Updated title across {len(res['updated_files'])} file(s): "
                f"{res['title']!r} (short={res['short_title']!r})"
            )
            for msg in res["parity"]["mismatches"]:
                print(f"  PARITY: {msg}", file=sys.stderr)
            for err in res["style"].get("errors", []):
                print(f"  ERROR: {err}", file=sys.stderr)
            return 0 if res["passed"] else 1

        if args.command == "audit-readability":
            res = audit_readability(
                args.tex_path,
                max_paragraph_words=args.max_paragraph_words,
                max_sentence_words=args.max_sentence_words,
                max_semicolons_per_sentence=args.max_semicolons,
                strict=args.strict,
            )
            parity_ok = True
            if args.check_title_parity:
                parity = check_title_parity(args.tex_path.resolve().parent)
                res["title_parity"] = parity
                parity_ok = parity["passed"]
                if not parity_ok:
                    res["passed"] = False
            _write_optional_json(res, args.output)
            status = "PASS" if res["passed"] else "FAIL"
            print(
                f"[{status}] {Path(res['tex_file']).name}: "
                f"paras={res['paragraph_count']} (med={res['median_paragraph_words']}w, max={res['max_paragraph_words']}w), "
                f"sents={res['sentence_count']} (med={res['median_sentence_words']}w, max={res['max_sentence_words']}w), "
                f"telegraphic={len(res['telegraphic_hits'])}, "
                f"errors={res['error_count']}, warnings={res['warning_count']}"
            )
            for err in res["errors"]:
                print(f"  ERROR: {err}", file=sys.stderr)
            for warn in res["warnings"]:
                print(f"  WARN: {warn}", file=sys.stderr)
            if args.check_title_parity and not parity_ok:
                for msg in res["title_parity"]["mismatches"]:
                    print(f"  PARITY: {msg}", file=sys.stderr)
            return 0 if res["passed"] else 1
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
