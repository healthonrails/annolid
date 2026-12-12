#!/usr/bin/env python3
"""Reusable LaTeX manuscript auditing, contact-sheet rendering, and arXiv packaging CLI.

Distilled from Annolid's publication workflows to accelerate future research papers
(Nature Methods 2-column & classic arXiv AutoTeX 1-column packages).

Subcommands:
  audit           Audit Abstract length/citations, BibTeX/bibitem completeness, ASCII
                  purity, machine-local path leaks, and optional pdflatex compile checks.
  audit-citations Parse .bib/.tex references, catch fake repo @techreports, unverified
                  Annolid co-authors, initial-only author lists, and export search queries.
  audit-prose-math Audit scholarly tone (no exclamation marks, no ALL-CAPS shouting,
                  hype warnings) and mathematical hygiene (duplicate labels, undefined
                  refs, unreferenced eq/theorem labels, and theorem-to-proof parity).
  check-sync      Verify citation-key, bibliography-key, math/proof, and PDF metadata
                  parity between two manuscript editions (2-column journal vs. 1-column arXiv).
  render-sheets   Render a compiled PDF into compact multi-page PNG contact sheets for
                  rapid visual inspection.
  init-arxiv      Scaffold a clean arXiv submission directory from the shared arxiv.sty
                  template (including Makefile and ARXIV_SUBMISSION.md).
  package-arxiv   Compile main.tex + BibTeX, build a clean COPYFILE_DISABLE=1 arXiv
                  upload .tar.gz (excluding PDFs/PNGs/aux), and run an isolated
                  clean-room arXiv AutoTeX pdflatex-only verification build.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from typing import Any, Dict, List, Optional, Set, Tuple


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
        # Strip unescaped % comments
        cleaned = re.sub(r"(?<!\\)%.*$", "", line)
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
    text = bib_path.read_text(encoding="utf-8")
    return set(re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", text))


def _collect_defined_and_cited_keys(
    tex_path: Path, tex: str
) -> Tuple[Set[str], Set[str]]:
    clean = _strip_latex_comments(tex)
    cited: Set[str] = set()
    for grp in re.findall(
        r"\\cite(?:t|p|author|year|alp|alt)?\*?(?:\[[^\]]*\])*\{([^}]+)\}",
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
        if "Warning:" in line or "Undefined" in line
    ]
    overfull = [
        line.strip()
        for line in log_text.splitlines()
        if line.lstrip().startswith("Overfull \\hbox")
    ]
    pages: Optional[int] = None
    m = re.search(r"Output written on [^\n]+\((\d+)\s+pages?", log_text)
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
) -> Dict[str, Any]:
    stem = Path(tex_filename).stem
    cmd_pdf = [
        "pdflatex",
        "-interaction=nonstopmode",
        "-halt-on-error",
        tex_filename,
    ]
    proc = subprocess.run(
        cmd_pdf, cwd=work_dir, capture_output=True, text=True, check=False
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"pdflatex pass 1 failed (exit {proc.returncode}):\n{proc.stdout[-1200:]}"
        )

    bib_output = ""
    if run_bibtex:
        bproc = subprocess.run(
            ["bibtex", stem], cwd=work_dir, capture_output=True, text=True, check=False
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
            cmd_pdf, cwd=work_dir, capture_output=True, text=True, check=False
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
            shutil.copytree(tex_path.parent, tmp_dir / "work", dirs_exist_ok=True)
            work = tmp_dir / "work"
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
        "\\date{\\today}\n\n"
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

    makefile = (
        "TARBALL = ../arxiv_submission.tar.gz\n\n"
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
) -> Dict[str, Any]:
    """Compile arXiv bundle, pack clean tarball (no PDF/PNG/aux), and verify clean-room AutoTeX."""
    arxiv_dir = arxiv_dir.resolve()
    output_tarball = output_tarball.resolve()
    tex_file = arxiv_dir / tex_filename
    if not tex_file.is_file():
        raise FileNotFoundError(f"Main TeX file not found: {tex_file}")

    tex_content = tex_file.read_text(encoding="utf-8")
    uses_bib = bool(
        re.search(r"\\bibliography\{[^}]+\}", _strip_latex_comments(tex_content))
    )

    local_build = _run_tex_compile(arxiv_dir, tex_filename, run_bibtex=uses_bib)
    stem = tex_file.stem
    for suffix in (".aux", ".blg", ".log", ".out", ".toc", ".fls", ".fdb_latexmk"):
        aux = arxiv_dir / f"{stem}{suffix}"
        if aux.exists():
            aux.unlink()

    # Collect strictly arXiv-allowed upload files (no compiled main.pdf, no PNG, no .DS_Store)
    members: List[Path] = [tex_file]
    for pattern in ("*.sty", "*.cls", "*.bst", "*.bib", "*.bbl"):
        for cand in sorted(arxiv_dir.glob(pattern)):
            if cand not in members:
                members.append(cand)
    fig_dir = arxiv_dir / "figures"
    if fig_dir.is_dir():
        for pdf_fig in sorted(fig_dir.glob("*.pdf")):
            members.append(pdf_fig)

    output_tarball.parent.mkdir(parents=True, exist_ok=True)
    prev_copyfile = os.environ.get("COPYFILE_DISABLE")
    os.environ["COPYFILE_DISABLE"] = "1"
    try:
        with tarfile.open(output_tarball, "w:gz") as tf:
            for item in members:
                rel = item.relative_to(arxiv_dir).as_posix()
                tf.add(item, arcname=rel)
    finally:
        if prev_copyfile is None:
            os.environ.pop("COPYFILE_DISABLE", None)
        else:
            os.environ["COPYFILE_DISABLE"] = prev_copyfile

    cleanroom_info: Optional[Dict[str, Any]] = None
    if cleanroom_verify:
        with tempfile.TemporaryDirectory(prefix="arxiv_cleanroom_") as tmp:
            cr_dir = Path(tmp)
            with tarfile.open(output_tarball, "r:gz") as tf:
                # Safe extraction check against traversal
                for m in tf.getmembers():
                    if m.name.startswith("/") or ".." in Path(m.name).parts:
                        raise ValueError(f"Unsafe archive member: {m.name}")
                try:
                    tf.extractall(cr_dir, filter="data")
                except TypeError:
                    tf.extractall(cr_dir)
            # Mimic arXiv AutoTeX: pdflatex ONLY (no bibtex; relies on packaged .bbl)
            cleanroom_info = _run_tex_compile(cr_dir, tex_filename, run_bibtex=False)

    passed = (
        local_build["warning_count"] == 0
        and local_build["overfull_count"] == 0
        and not local_build["bibtex_warnings"]
        and (
            cleanroom_info is None
            or (
                cleanroom_info["warning_count"] == 0
                and cleanroom_info["overfull_count"] == 0
                and cleanroom_info["pages"] == local_build["pages"]
            )
        )
    )
    return {
        "passed": passed,
        "tarball": str(output_tarball),
        "tarball_bytes": output_tarball.stat().st_size,
        "members": [m.relative_to(arxiv_dir).as_posix() for m in members],
        "local_build": local_build,
        "cleanroom_autotex": cleanroom_info,
    }


def _parse_bib_entries(bib_path: Path) -> List[Dict[str, Any]]:
    """Parse BibTeX entries into structured dicts without third-party dependencies."""
    text = bib_path.read_text(encoding="utf-8")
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
                while j < bn and body[j] != '"':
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

    for bf in bib_files:
        for entry in _parse_bib_entries(bf):
            key = entry["key"]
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
    """Return document body (excluding preamble and bibliography) and 1-based start line."""
    begin_m = re.search(r"\\begin\{document\}", tex)
    start_idx = begin_m.end() if begin_m else 0
    start_line = tex[:start_idx].count("\n") + 1

    body = tex[start_idx:]
    end_candidates: List[int] = []
    for pat in (
        r"\\begin\{thebibliography\}",
        r"\\bibliography\{",
        r"\\end\{document\}",
    ):
        m = re.search(pat, body)
        if m:
            end_candidates.append(m.start())
    if end_candidates:
        body = body[: min(end_candidates)]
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
    # 3. Keep visible text of \href{url}{text} but drop raw URL
    s = re.sub(r"\\href\{[^}]*\}\{([^{}]*)\}", r"\1", s)
    # 4. Strip non-prose commands (URLs, code spans, labels/refs, cites, graphics, colors)
    for cmd_pat in (
        r"\\(?:url|code|texttt|verb\|[^|]*\||label|(?:eq|page|auto|c|C)?ref\*?|"
        r"cite(?:t|p|author|year|alp|alt)?\*?(?:\[[^\]]*\])*|includegraphics(?:\[[^\]]*\])*)"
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


def _write_optional_json(payload: Dict[str, Any], output_path: Optional[str]) -> None:
    if output_path:
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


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
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
