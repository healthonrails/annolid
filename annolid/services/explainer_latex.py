"""Publication-grade LaTeX, STIX mathtext, matrix, arrow, brace & boxed renderer.

Extracted from :mod:`annolid.services.explainer_video_board` so LaTeX parsing,
STIX validation, and vector composite layout live in a dedicated lean module
with zero eager ``qtpy`` / ``matplotlib`` / ``numpy`` imports.
"""

from __future__ import annotations

from collections import OrderedDict
import math
import os
from pathlib import Path
import re
import sys
import tempfile
from typing import Any, Mapping, Sequence

_DEFAULT_TEXT_COLOR = "#F8FAFC"
_DEFAULT_SUBTEXT_COLOR = "#CBD5E1"
_DEFAULT_FONT_NOTE = "Georgia"


def _clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else float(x))


def _qcol(hex_str: str, alpha: float = 1.0):
    from qtpy import QtGui

    c = QtGui.QColor(hex_str)
    c.setAlphaF(_clamp01(alpha))
    return c


def _make_font(
    family: str,
    size: int,
    *,
    bold: bool = False,
    italic: bool = False,
):
    from qtpy import QtGui

    f = QtGui.QFont(family)
    f.setPixelSize(int(size))
    f.setBold(bool(bold))
    f.setItalic(bool(italic))
    return f


_LATEX_CACHE_MAX_SIZE = 512
_LATEX_CACHE: OrderedDict[tuple[str, int, str, int], Any] = OrderedDict()


_TEX_UNICODE_FALLBACK: tuple[tuple[str, str], ...] = (
    (r"\Longleftrightarrow", "⇔"),
    (r"\Longrightarrow", "⇒"),
    (r"\Longleftarrow", "⇐"),
    (r"\longrightarrow", "→"),
    (r"\longleftarrow", "←"),
    (r"\longleftrightarrow", "↔"),
    (r"\iff", "⇔"),
    (r"\implies", "⇒"),
    (r"\impliedby", "⇐"),
    (r"\Rightarrow", "⇒"),
    (r"\rightarrow", "→"),
    (r"\leftarrow", "←"),
    (r"\to", "→"),
    (r"\approx", "≈"),
    (r"\neq", "≠"),
    (r"\leq", "≤"),
    (r"\geq", "≥"),
    (r"\le", "≤"),
    (r"\ge", "≥"),
    (r"\pm", "±"),
    (r"\times", "×"),
    (r"\cdot", "·"),
    (r"\partial", "∂"),
    (r"\nabla", "∇"),
    (r"\infty", "∞"),
    (r"\sum", "∑"),
    (r"\int", "∫"),
    (r"\sqrt", "√"),
    (r"\top", "ᵀ"),
    (r"\perp", "⊥"),
    (r"\Theta", "Θ"),
    (r"\theta", "θ"),
    (r"\Gamma", "Γ"),
    (r"\Delta", "Δ"),
    (r"\Sigma", "Σ"),
    (r"\sigma", "σ"),
    (r"\lambda", "λ"),
    (r"\alpha", "α"),
    (r"\beta", "β"),
    (r"\mu", "μ"),
    (r"\pi", "π"),
    (r"\tau", "τ"),
    (r"\epsilon", "ε"),
    (r"\qquad", "   "),
    (r"\quad", "  "),
    (r"\;", " "),
    (r"\,", " "),
    (r"\!", ""),
)

_MATRIX_ENV_BRACKETS: dict[str, str] = {
    "bmatrix": "square",
    "pmatrix": "round",
    "vmatrix": "det",
    "Vmatrix": "norm",
    "Bmatrix": "curly",
    "matrix": "none",
    "smallmatrix": "none",
    "cases": "cases",
    "aligned": "none",
    "array": "none",
}

_DELIMITERLESS_MATRIX_ENVS: frozenset[str] = frozenset(
    {"array", "matrix", "smallmatrix", "aligned"}
)

_TEX_DIMEN_RE = re.compile(
    r"^\s*-?\d+(?:\.\d+)?\s*(?:pt|em|ex|mm|cm|in|px|bp|dd|cc|sp|mu)\s*$"
)

_LEFT_DELIM_TO_BRACKETS: dict[str, str] = {
    "[": "square",
    "(": "round",
    "|": "det",
    r"\|": "norm",
    r"\Vert": "norm",
    r"\{": "curly",
    ".": "none",
}


def _read_braced_group(tex: str, idx: int) -> tuple[str, int] | None:
    """Read a balanced ``{...}`` group starting at ``idx`` (ignoring leading whitespace)."""
    n = len(tex)
    j = idx
    while j < n and tex[j].isspace():
        j += 1
    if j >= n or tex[j] != "{":
        return None
    depth = 0
    start = j + 1
    while j < n:
        ch = tex[j]
        if ch == "\\" and j + 1 < n:
            j += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return tex[start:j], j + 1
        j += 1
    return None


def _read_script_atom(tex: str, idx: int) -> tuple[str, int] | None:
    """Read one TeX superscript/subscript argument (``{...}``, ``\\cmd``, or single char)."""
    n = len(tex)
    j = idx
    while j < n and tex[j].isspace():
        j += 1
    if j >= n:
        return None
    if tex[j] == "{":
        return _read_braced_group(tex, j)
    if tex[j] == "\\":
        k = j + 1
        while k < n and tex[k].isalpha():
            k += 1
        if k == j + 1 and k < n:
            k += 1
        return tex[j:k], k
    return tex[j], j + 1


def _replace_cmd_with_group(tex: str, cmd: str, new_cmd: str) -> str:
    """Replace ``\\cmd{...}`` with ``\\new_cmd{...}`` safely across nested braces."""
    token = "\\" + cmd
    out: list[str] = []
    i = 0
    n = len(tex)
    while i < n:
        if tex.startswith(token, i) and (
            i + len(token) == n or not tex[i + len(token)].isalpha()
        ):
            grp = _read_braced_group(tex, i + len(token))
            if grp is not None:
                inner, end_idx = grp
                out.append(f"\\{new_cmd}{{{inner}}}")
                i = end_idx
                continue
        out.append(tex[i])
        i += 1
    return "".join(out)


def _replace_arrow_cmd(tex: str, cmd: str, replacement: str) -> str:
    """Replace LaTeX extensible arrow commands (e.g. ``\\xrightarrow{...}``) safely."""
    out: list[str] = []
    i = 0
    n = len(tex)
    token = "\\" + cmd
    while i < n:
        if tex.startswith(token, i) and (
            i + len(token) == n or not tex[i + len(token)].isalpha()
        ):
            j = i + len(token)
            while j < n and tex[j].isspace():
                j += 1
            if j < n and tex[j] == "[":
                depth = 0
                while j < n:
                    if tex[j] == "\\" and j + 1 < n:
                        j += 2
                        continue
                    if tex[j] == "[":
                        depth += 1
                    elif tex[j] == "]":
                        depth -= 1
                        if depth == 0:
                            j += 1
                            break
                    j += 1
            grp = _read_braced_group(tex, j)
            if grp is not None:
                _inner, j = grp
            out.append(replacement)
            i = j
        else:
            out.append(tex[i])
            i += 1
    return "".join(out)


def _replace_text_cmd(tex: str) -> str:
    """Replace ``\\text{...}`` with ``\\mathrm{...}`` safely across nested/escaped braces."""
    token = r"\text"
    out: list[str] = []
    i = 0
    n = len(tex)
    while i < n:
        if tex.startswith(token, i) and (
            i + len(token) == n or not tex[i + len(token)].isalpha()
        ):
            grp = _read_braced_group(tex, i + len(token))
            if grp is not None:
                inner, end_idx = grp
                cleaned = (
                    inner.replace(r"\&", "&")
                    .replace(r"\%", "%")
                    .replace(r"\_", "_")
                    .replace("-", "\u2010")
                )
                formatted = re.sub(r"\s+", r"\\ ", cleaned)
                out.append(f"\\mathrm{{{formatted}}}")
                i = end_idx
                continue
        out.append(tex[i])
        i += 1
    return "".join(out)


def _normalize_mathtext_for_mpl(tex: str) -> str:
    """Normalize common LaTeX shorthands so Matplotlib mathtext parses cleanly."""
    clean = str(tex or "").strip()
    clean = re.sub(
        r"\\(?:textstyle|displaystyle|scriptstyle|scriptscriptstyle)(?![A-Za-z])",
        "",
        clean,
    )
    clean = re.sub(r"\\(?:Bigg|Big|bigg|big)[lr]?(?![A-Za-z])", "", clean)
    clean = _replace_cmd_with_group(clean, "bm", "boldsymbol")
    clean = _replace_cmd_with_group(clean, "operatorname", "mathrm")
    clean = re.sub(r"\\[td]frac(?![A-Za-z])", r"\\frac", clean)
    clean = re.sub(r"\\le(?![A-Za-z])", r"\\leq", clean)
    clean = re.sub(r"\\ge(?![A-Za-z])", r"\\geq", clean)
    clean = re.sub(r"\\ne(?![A-Za-z])", r"\\neq", clean)
    clean = re.sub(r"\\iff(?![A-Za-z])", r"\\Longleftrightarrow", clean)
    clean = re.sub(r"\\implies(?![A-Za-z])", r"\\Longrightarrow", clean)
    clean = re.sub(r"\\impliedby(?![A-Za-z])", r"\\Longleftarrow", clean)
    clean = re.sub(r"\\coloneqq(?![A-Za-z])", ":=", clean)
    clean = re.sub(r"\\eqqcolon(?![A-Za-z])", "=:", clean)
    clean = _replace_arrow_cmd(clean, "xrightarrow", r"\longrightarrow")
    clean = _replace_arrow_cmd(clean, "xleftarrow", r"\longleftarrow")
    clean = _replace_arrow_cmd(clean, "xleftrightarrow", r"\longleftrightarrow")
    clean = _replace_text_cmd(clean)
    clean = clean.replace(r"\&", "&")
    if not (clean.startswith("$") and clean.endswith("$")):
        clean = f"${clean}$"
    return clean


def _tex_to_unicode_fallback(tex: str) -> str:
    txt = str(tex or "").strip().strip("$")
    txt = re.sub(
        r"\\(?:textstyle|displaystyle|scriptstyle|scriptscriptstyle)(?![A-Za-z])",
        "",
        txt,
    )
    txt = re.sub(r"\\(?:Bigg|Big|bigg|big)[lr]?(?![A-Za-z])", "", txt)
    txt = re.sub(
        r"\\(?:mathrm|mathbf|mathit|boldsymbol|bm|mathbb|mathcal|operatorname|text)\{([^}]*)\}",
        r"\1",
        txt,
    )
    txt = re.sub(r"\\frac\{([^}]*)\}\{([^}]*)\}", r"(\1) / (\2)", txt)
    for src, dst in _TEX_UNICODE_FALLBACK:
        txt = re.sub(re.escape(src) + r"(?![A-Za-z])", dst, txt)
    txt = (
        txt.replace("{", "")
        .replace("}", "")
        .replace(r"\left", "")
        .replace(r"\right", "")
    )
    return re.sub(r"\s{2,}", " ", txt).strip() or " "


def _render_latex_qt_fallback(tex: str, *, font_size: int, color: str, dpi: int):
    from qtpy import QtCore, QtGui

    pretty = _tex_to_unicode_fallback(tex)
    px_size = max(14, int(round(font_size * (dpi / 72.0) * 0.72)))
    font = _make_font(_DEFAULT_FONT_NOTE, px_size, bold=False, italic=True)
    fm = QtGui.QFontMetricsF(font)
    w = max(24, int(math.ceil(fm.horizontalAdvance(pretty) + 28)))
    h = max(24, int(math.ceil(fm.height() + 20)))
    img = QtGui.QImage(w, h, QtGui.QImage.Format_ARGB32_Premultiplied)
    img.fill(QtCore.Qt.transparent)
    painter = QtGui.QPainter(img)
    painter.setRenderHint(QtGui.QPainter.TextAntialiasing)
    painter.setFont(font)
    painter.setPen(QtGui.QColor(color))
    painter.drawText(QtCore.QRectF(0, 0, w, h), QtCore.Qt.AlignCenter, pretty)
    painter.end()
    return img


def _draw_math_delimiters(
    p,
    x0: float,
    y0: float,
    total_w: float,
    total_h: float,
    *,
    brackets: str = "square",
    color: str = _DEFAULT_SUBTEXT_COLOR,
    stroke_w: float = 2.8,
    hook: float = 11.0,
) -> None:
    """Draw crisp vector matrix/determinant/cases delimiters around a bounding box."""
    from qtpy import QtCore, QtGui

    kind = str(brackets or "square").strip().lower()
    if kind in ("none", ""):
        return

    pen = QtGui.QPen(
        QtGui.QColor(color),
        max(1.4, float(stroke_w)),
        QtCore.Qt.SolidLine,
        QtCore.Qt.RoundCap,
        QtCore.Qt.RoundJoin,
    )
    p.setPen(pen)
    p.setBrush(QtCore.Qt.NoBrush)

    x1 = x0 + total_w
    y1 = y0 + total_h
    ym = y0 + total_h * 0.5
    hk = max(6.0, float(hook))

    if kind == "square":
        lp = QtGui.QPainterPath()
        lp.moveTo(x0 + hk, y0)
        lp.lineTo(x0, y0)
        lp.lineTo(x0, y1)
        lp.lineTo(x0 + hk, y1)
        p.drawPath(lp)

        rp = QtGui.QPainterPath()
        rp.moveTo(x1 - hk, y0)
        rp.lineTo(x1, y0)
        rp.lineTo(x1, y1)
        rp.lineTo(x1 - hk, y1)
        p.drawPath(rp)
    elif kind == "round":
        curve = hk * 1.15
        lp = QtGui.QPainterPath()
        lp.moveTo(x0 + curve, y0)
        lp.cubicTo(
            x0 - curve * 0.22,
            y0 + total_h * 0.24,
            x0 - curve * 0.22,
            y0 + total_h * 0.76,
            x0 + curve,
            y1,
        )
        p.drawPath(lp)

        rp = QtGui.QPainterPath()
        rp.moveTo(x1 - curve, y0)
        rp.cubicTo(
            x1 + curve * 0.22,
            y0 + total_h * 0.24,
            x1 + curve * 0.22,
            y0 + total_h * 0.76,
            x1 - curve,
            y1,
        )
        p.drawPath(rp)
    elif kind == "det":
        p.drawLine(QtCore.QPointF(x0 + 2.0, y0), QtCore.QPointF(x0 + 2.0, y1))
        p.drawLine(QtCore.QPointF(x1 - 2.0, y0), QtCore.QPointF(x1 - 2.0, y1))
    elif kind == "norm":
        sep = max(3.6, float(stroke_w) * 1.85)
        p.drawLine(QtCore.QPointF(x0 + 1.5, y0), QtCore.QPointF(x0 + 1.5, y1))
        p.drawLine(
            QtCore.QPointF(x0 + 1.5 + sep, y0), QtCore.QPointF(x0 + 1.5 + sep, y1)
        )
        p.drawLine(
            QtCore.QPointF(x1 - 1.5 - sep, y0), QtCore.QPointF(x1 - 1.5 - sep, y1)
        )
        p.drawLine(QtCore.QPointF(x1 - 1.5, y0), QtCore.QPointF(x1 - 1.5, y1))
    elif kind in ("curly", "cases"):
        bx_tip = x0
        bx_mid = x0 + hk * 0.55
        bx_end = x0 + hk * 1.10
        lp = QtGui.QPainterPath()
        lp.moveTo(bx_tip, ym)
        lp.cubicTo(
            bx_mid,
            ym - total_h * 0.08,
            bx_mid,
            y0 + total_h * 0.08,
            bx_end,
            y0,
        )
        lp.moveTo(bx_tip, ym)
        lp.cubicTo(
            bx_mid,
            ym + total_h * 0.08,
            bx_mid,
            y1 - total_h * 0.08,
            bx_end,
            y1,
        )
        p.drawPath(lp)

        if kind == "curly":
            rx_tip = x1
            rx_mid = x1 - hk * 0.55
            rx_end = x1 - hk * 1.10
            rp = QtGui.QPainterPath()
            rp.moveTo(rx_tip, ym)
            rp.cubicTo(
                rx_mid,
                ym - total_h * 0.08,
                rx_mid,
                y0 + total_h * 0.08,
                rx_end,
                y0,
            )
            rp.moveTo(rx_tip, ym)
            rp.cubicTo(
                rx_mid,
                ym + total_h * 0.08,
                rx_mid,
                y1 - total_h * 0.08,
                rx_end,
                y1,
            )
            p.drawPath(rp)


def _split_top_level_matrix_rows(body: str) -> list[list[str]]:
    """Split a matrix/cases/aligned body on top-level ``\\\\`` rows and ``&`` columns."""
    rows: list[list[str]] = []
    cur_row: list[str] = []
    buf: list[str] = []
    i = 0
    n = len(body)
    brace_depth = 0
    env_depth = 0
    while i < n:
        if body.startswith(r"\begin{", i):
            grp = _read_braced_group(body, i + 6)
            if grp is not None:
                env_depth += 1
                buf.append(body[i : grp[1]])
                i = grp[1]
                continue
        elif body.startswith(r"\end{", i):
            grp = _read_braced_group(body, i + 4)
            if grp is not None:
                env_depth = max(0, env_depth - 1)
                buf.append(body[i : grp[1]])
                i = grp[1]
                continue

        if env_depth == 0 and brace_depth == 0:
            if body.startswith(r"\\", i):
                cur_row.append("".join(buf).strip())
                rows.append(cur_row)
                cur_row = []
                buf = []
                i += 2
                # Skip optional row-spacing argument like \\[4pt], but preserve
                # literal brackets starting the next row (e.g. \\ [0,1]).
                j = i
                while j < n and body[j].isspace():
                    j += 1
                if j < n and body[j] == "[":
                    end_opt = body.find("]", j + 1)
                    if end_opt != -1 and _TEX_DIMEN_RE.match(body[j + 1 : end_opt]):
                        i = end_opt + 1
                continue
            if body[i] == "&":
                cur_row.append("".join(buf).strip())
                buf = []
                i += 1
                continue

        if body[i] == "\\" and i + 1 < n:
            buf.append(body[i : i + 2])
            i += 2
            continue
        if body[i] == "{":
            brace_depth += 1
        elif body[i] == "}":
            brace_depth = max(0, brace_depth - 1)
        buf.append(body[i])
        i += 1

    tail = "".join(buf).strip()
    if tail or cur_row:
        cur_row.append(tail)
        rows.append(cur_row)
    # Trim trailing empty row produced by a final "\\" before \end{...}
    while rows and all(not c for c in rows[-1]):
        rows.pop()
    return rows


def _parse_array_col_spec(spec: str) -> tuple[list[str], list[int]]:
    """Parse LaTeX ``array`` column specification (e.g. ``cc|c`` -> aligns & divider cols)."""
    aligns: list[str] = []
    dividers: list[int] = []
    for ch in str(spec or ""):
        if ch == "l":
            aligns.append("left")
        elif ch == "r":
            aligns.append("right")
        elif ch == "c":
            aligns.append("center")
        elif ch == "|":
            if aligns:
                dividers.append(len(aligns))
    return aligns, dividers


def _parse_composite_latex_tokens(tex: str) -> list[dict[str, Any]]:
    """Tokenize top-level matrix/cases/aligned environments and ``\\underbrace`` blocks."""
    tokens: list[dict[str, Any]] = []
    buf: list[str] = []
    i = 0
    n = len(tex)
    brace_depth = 0

    def _flush_buf() -> None:
        raw = "".join(buf).strip()
        buf.clear()
        if raw:
            tokens.append({"kind": "tex", "tex": raw})

    while i < n:
        if brace_depth == 0:
            # Check for optional \left<delim> immediately preceding a delimiterless
            # matrix environment (array, matrix, smallmatrix, aligned) with a matching
            # \right<delim> immediately after \end{...}.
            left_override: str | None = None
            left_delim_tok = ""
            env_start = i
            if tex.startswith(r"\left", i) and (i + 5 == n or not tex[i + 5].isalpha()):
                j = i + 5
                while j < n and tex[j].isspace():
                    j += 1
                delim_tok = ""
                for cand in (r"\Vert", r"\|", r"\{", "[", "(", "|", "."):
                    if tex.startswith(cand, j):
                        delim_tok = cand
                        j += len(cand)
                        break
                if delim_tok:
                    k = j
                    while k < n and tex[k].isspace():
                        k += 1
                    if tex.startswith(r"\begin{", k):
                        cand_name_grp = _read_braced_group(tex, k + 6)
                        if (
                            cand_name_grp is not None
                            and cand_name_grp[0].strip() in _DELIMITERLESS_MATRIX_ENVS
                        ):
                            left_override = _LEFT_DELIM_TO_BRACKETS.get(delim_tok)
                            left_delim_tok = delim_tok
                            env_start = k

            if tex.startswith(r"\begin{", env_start):
                name_grp = _read_braced_group(tex, env_start + 6)
                if name_grp is not None and name_grp[0].strip() in _MATRIX_ENV_BRACKETS:
                    env_name = name_grp[0].strip()
                    scan = name_grp[1]
                    depth = 1
                    body_start = scan
                    body_end = -1
                    end_after = -1
                    while scan < n:
                        if tex.startswith(r"\begin{", scan):
                            g2 = _read_braced_group(tex, scan + 6)
                            if g2 is not None:
                                depth += 1
                                scan = g2[1]
                                continue
                        elif tex.startswith(r"\end{", scan):
                            g2 = _read_braced_group(tex, scan + 4)
                            if g2 is not None:
                                depth -= 1
                                if depth == 0:
                                    body_end = scan
                                    end_after = g2[1]
                                    break
                                scan = g2[1]
                                continue
                        scan += 1

                    if body_end != -1:
                        after = end_after
                        matched_right_delim = ""
                        if left_override is not None:
                            rj = after
                            while rj < n and tex[rj].isspace():
                                rj += 1
                            if tex.startswith(r"\right", rj) and (
                                rj + 6 == n or not tex[rj + 6].isalpha()
                            ):
                                rk = rj + 6
                                while rk < n and tex[rk].isspace():
                                    rk += 1
                                for cand in (
                                    r"\Vert",
                                    r"\|",
                                    r"\}",
                                    "]",
                                    ")",
                                    "|",
                                    ".",
                                ):
                                    if tex.startswith(cand, rk):
                                        matched_right_delim = cand
                                        after = rk + len(cand)
                                        break
                        # If a leading \left was tentatively matched but no closing
                        # \right immediately follows \end{...}, do not absorb \left.
                        if left_override is not None and not matched_right_delim:
                            buf.append(tex[i])
                            i += 1
                            continue

                        _flush_buf()
                        body = tex[body_start:body_end]

                        # Consume optional post-matrix ^sup / _sub scripts
                        sup_tex = ""
                        sub_tex = ""
                        for _ in range(2):
                            sj = after
                            while sj < n and tex[sj].isspace():
                                sj += 1
                            if sj < n and tex[sj] in ("^", "_"):
                                op = tex[sj]
                                atom = _read_script_atom(tex, sj + 1)
                                if atom is not None:
                                    if op == "^" and not sup_tex:
                                        sup_tex, after = atom
                                        continue
                                    if op == "_" and not sub_tex:
                                        sub_tex, after = atom
                                        continue
                            break

                        col_aligns: list[str] = []
                        vdividers: list[int] = []
                        if env_name == "array":
                            spec_grp = _read_braced_group(body, 0)
                            if spec_grp is not None:
                                col_aligns, vdividers = _parse_array_col_spec(
                                    spec_grp[0]
                                )
                                body = body[spec_grp[1] :]

                        if left_override is not None:
                            if left_delim_tok == r"\{" and matched_right_delim == ".":
                                brackets = "cases"
                            else:
                                brackets = left_override
                        else:
                            brackets = _MATRIX_ENV_BRACKETS[env_name]
                        raw_rows = _split_top_level_matrix_rows(body)
                        clean_rows: list[list[str]] = []
                        hdividers: list[int] = []
                        for row in raw_rows:
                            if row and re.match(r"^\s*\\hline(?![A-Za-z])", row[0]):
                                if clean_rows:
                                    hdividers.append(len(clean_rows))
                                row = [
                                    re.sub(
                                        r"^\s*(?:\\hline(?![A-Za-z])\s*)+",
                                        "",
                                        row[0],
                                    ),
                                    *row[1:],
                                ]
                            if any(cell.strip() for cell in row):
                                clean_rows.append(row)
                        tokens.append(
                            {
                                "kind": "env",
                                "env": env_name,
                                "brackets": brackets,
                                "rows": clean_rows,
                                "col_aligns": col_aligns,
                                "vdividers": vdividers,
                                "hdividers": hdividers,
                                "sup": sup_tex,
                                "sub": sub_tex,
                            }
                        )
                        i = after
                        continue

            if tex.startswith(r"\underbrace", i) and (
                i + 11 == n or not tex[i + 11].isalpha()
            ):
                expr_grp = _read_braced_group(tex, i + 11)
                if expr_grp is not None:
                    expr_tex, after = expr_grp
                    lbl_tex = ""
                    sj = after
                    while sj < n and tex[sj].isspace():
                        sj += 1
                    if sj < n and tex[sj] == "_":
                        atom = _read_script_atom(tex, sj + 1)
                        if atom is not None:
                            lbl_tex, after = atom
                    _flush_buf()
                    tokens.append(
                        {
                            "kind": "brace",
                            "side": "bottom",
                            "expr": expr_tex.strip(),
                            "label": lbl_tex.strip(),
                        }
                    )
                    i = after
                    continue

            if tex.startswith(r"\overbrace", i) and (
                i + 10 == n or not tex[i + 10].isalpha()
            ):
                expr_grp = _read_braced_group(tex, i + 10)
                if expr_grp is not None:
                    expr_tex, after = expr_grp
                    lbl_tex = ""
                    sj = after
                    while sj < n and tex[sj].isspace():
                        sj += 1
                    if sj < n and tex[sj] == "^":
                        atom = _read_script_atom(tex, sj + 1)
                        if atom is not None:
                            lbl_tex, after = atom
                    _flush_buf()
                    tokens.append(
                        {
                            "kind": "brace",
                            "side": "top",
                            "expr": expr_tex.strip(),
                            "label": lbl_tex.strip(),
                        }
                    )
                    i = after
                    continue

            matched_xarrow = False
            for xcmd, xdir in (
                (r"\xleftrightarrow", "both"),
                (r"\xrightarrow", "right"),
                (r"\xleftarrow", "left"),
            ):
                if tex.startswith(xcmd, i) and (
                    i + len(xcmd) == n or not tex[i + len(xcmd)].isalpha()
                ):
                    j = i + len(xcmd)
                    while j < n and tex[j].isspace():
                        j += 1
                    sub_tex = ""
                    if j < n and tex[j] == "[":
                        depth = 0
                        s0 = j + 1
                        while j < n:
                            if tex[j] == "\\" and j + 1 < n:
                                j += 2
                                continue
                            if tex[j] == "[":
                                depth += 1
                            elif tex[j] == "]":
                                depth -= 1
                                if depth == 0:
                                    sub_tex = tex[s0:j].strip()
                                    j += 1
                                    break
                            j += 1
                    sup_grp = _read_braced_group(tex, j)
                    if sup_grp is not None:
                        sup_tex, after = sup_grp
                        _flush_buf()
                        tokens.append(
                            {
                                "kind": "xarrow",
                                "dir": xdir,
                                "sup": sup_tex.strip(),
                                "sub": sub_tex,
                            }
                        )
                        i = after
                        matched_xarrow = True
                    break
            if matched_xarrow:
                continue

            matched_stack = False
            for scmd, is_under in (
                (r"\overset", False),
                (r"\stackrel", False),
                (r"\underset", True),
            ):
                if tex.startswith(scmd, i) and (
                    i + len(scmd) == n or not tex[i + len(scmd)].isalpha()
                ):
                    g1 = _read_braced_group(tex, i + len(scmd))
                    g2 = _read_braced_group(tex, g1[1]) if g1 is not None else None
                    if g1 is not None and g2 is not None:
                        _flush_buf()
                        tokens.append(
                            {
                                "kind": "stacked",
                                "base": g2[0].strip(),
                                "top": "" if is_under else g1[0].strip(),
                                "bot": g1[0].strip() if is_under else "",
                            }
                        )
                        i = g2[1]
                        matched_stack = True
                    break
            if matched_stack:
                continue

            if tex.startswith(r"\boxed", i) and (
                i + 6 == n or not tex[i + 6].isalpha()
            ):
                bgrp = _read_braced_group(tex, i + 6)
                if bgrp is not None:
                    _flush_buf()
                    tokens.append({"kind": "boxed", "expr": bgrp[0].strip()})
                    i = bgrp[1]
                    continue

        if tex[i] == "\\" and i + 1 < n and tex[i + 1] in ("{", "}", "\\"):
            buf.append(tex[i : i + 2])
            i += 2
            continue
        if tex[i] == "{":
            brace_depth += 1
        elif tex[i] == "}":
            brace_depth = max(0, brace_depth - 1)
        buf.append(tex[i])
        i += 1

    _flush_buf()
    return tokens


def _trim_qimage_alpha(img, *, pad_x: int = 2, pad_y: int = 2):
    """Trim excess transparent horizontal margins and symmetric vertical margins.

    Preserves the exact vertical midpoint of the rendered glyph box while removing
    Matplotlib's redundant ``pad_inches`` whitespace so inline math hugs adjacent
    punctuation and parentheses cleanly.
    """
    from qtpy import QtCore

    w = int(img.width())
    h = int(img.height())
    if w <= 2 * pad_x + 2 or h <= 2 * pad_y + 2:
        return img

    try:
        import numpy as np

        ptr = img.constBits()
        bpl = int(img.bytesPerLine())
        buf = np.frombuffer(ptr, dtype=np.uint8, count=h * bpl).reshape((h, bpl))
        # Format_ARGB32_Premultiplied stores bytes B, G, R, A on little-endian hosts
        # and A, R, G, B on big-endian hosts.
        alpha_offset = 3 if sys.byteorder == "little" else 0
        alpha = buf[:, alpha_offset : w * 4 : 4]
        ys, xs = np.nonzero(alpha > 4)
        if xs.size == 0 or ys.size == 0:
            return img
        x_min, x_max = int(xs.min()), int(xs.max())
        y_min, y_max = int(ys.min()), int(ys.max())
    except (ImportError, TypeError, ValueError, RuntimeError):
        return img

    nx0 = max(0, x_min - int(pad_x))
    nx1 = min(w - 1, x_max + int(pad_x))
    top_empty = y_min
    bot_empty = (h - 1) - y_max
    sym_trim_y = max(0, min(top_empty, bot_empty) - int(pad_y))
    ny0 = sym_trim_y
    ny1 = (h - 1) - sym_trim_y
    if nx0 == 0 and nx1 == w - 1 and ny0 == 0 and ny1 == h - 1:
        return img
    return img.copy(QtCore.QRect(nx0, ny0, nx1 - nx0 + 1, ny1 - ny0 + 1))


def _render_simple_latex_qimage(
    tex: str,
    *,
    font_size: int,
    color: str,
    dpi: int,
):
    """Render a non-composite LaTeX mathtext string via Matplotlib STIX or Qt fallback."""
    import io
    from qtpy import QtGui

    try:
        mpl_dir = Path(tempfile.gettempdir()) / "annolid_mpl_cache"
        mpl_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("MPLCONFIGDIR", str(mpl_dir))

        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return _render_latex_qt_fallback(tex, font_size=font_size, color=color, dpi=dpi)

    plt.rcParams["mathtext.fontset"] = "stix"
    clean_tex = _normalize_mathtext_for_mpl(tex)

    fig = plt.figure(figsize=(0.1, 0.1), dpi=dpi)
    fig.patch.set_alpha(0.0)
    fig.text(
        0.5, 0.5, clean_tex, color=color, fontsize=font_size, ha="center", va="center"
    )
    buf = io.BytesIO()
    try:
        fig.savefig(
            buf,
            format="png",
            dpi=dpi,
            transparent=True,
            bbox_inches="tight",
            pad_inches=0.05,
        )
    except Exception:
        plt.close(fig)
        return _render_latex_qt_fallback(tex, font_size=font_size, color=color, dpi=dpi)
    else:
        plt.close(fig)

    img = QtGui.QImage.fromData(buf.getvalue(), "PNG")
    if img.isNull():
        return _render_latex_qt_fallback(tex, font_size=font_size, color=color, dpi=dpi)
    img = img.convertToFormat(QtGui.QImage.Format_ARGB32_Premultiplied)
    return _trim_qimage_alpha(img, pad_x=2, pad_y=2)


def _render_matrix_env_token(
    tok: Mapping[str, Any],
    *,
    font_size: int,
    color: str,
    dpi: int,
) -> tuple[Any, float]:
    """Render a parsed matrix / cases / aligned environment token to ``(QImage, axis_y)``."""
    from qtpy import QtCore, QtGui

    env_name = str(tok["env"])
    brackets = str(tok["brackets"])
    rows: list[list[str]] = tok["rows"]
    col_aligns: list[str] = list(tok.get("col_aligns") or ())
    vdividers: list[int] = list(tok.get("vdividers") or ())
    hdividers: list[int] = list(tok.get("hdividers") or ())
    sup_tex = str(tok.get("sup") or "").strip()
    sub_tex = str(tok.get("sub") or "").strip()

    u_px = (float(dpi) / 200.0) * (float(font_size) / 26.0)
    cell_fs = max(
        12, int(round(font_size * (0.80 if env_name == "smallmatrix" else 0.92)))
    )
    if not rows:
        blank = QtGui.QImage(8, 8, QtGui.QImage.Format_ARGB32_Premultiplied)
        blank.fill(QtCore.Qt.transparent)
        return blank, 4.0

    n_rows = len(rows)
    n_cols = max(len(r) for r in rows)
    cell_imgs: list[list[tuple[Any, float, float]]] = []
    col_w = [0.0] * n_cols
    row_h = [0.0] * n_rows

    for r_i, row in enumerate(rows):
        row_out: list[tuple[Any, float, float]] = []
        for c_i in range(n_cols):
            cell_tex = row[c_i] if c_i < len(row) else ""
            if cell_tex:
                im = render_latex_qimage(
                    cell_tex, font_size=cell_fs, color=color, dpi=dpi
                )
                w, h = float(im.width()), float(im.height())
            else:
                im = None
                w, h = 0.0, float(cell_fs) * (dpi / 72.0) * 0.45
            row_out.append((im, w, h))
            col_w[c_i] = max(col_w[c_i], w)
            row_h[r_i] = max(row_h[r_i], h)
        cell_imgs.append(row_out)

    if env_name == "cases":
        col_gap = 34.0 * u_px
    elif env_name == "aligned":
        col_gap = 10.0 * u_px
    elif env_name == "smallmatrix":
        col_gap = 18.0 * u_px
    else:
        col_gap = 28.0 * u_px
    row_gap = (12.0 if env_name == "smallmatrix" else 16.0) * u_px

    inner_w = sum(col_w) + col_gap * max(0, n_cols - 1)
    inner_h = sum(row_h) + row_gap * max(0, n_rows - 1)

    pad_l = (
        26.0
        if brackets in ("curly", "cases", "round")
        else (22.0 if brackets != "none" else 6.0)
    ) * u_px
    pad_r = (
        26.0
        if brackets in ("curly", "round")
        else (6.0 if brackets in ("cases", "none") else 22.0)
    ) * u_px
    pad_y = (14.0 if brackets != "none" else 6.0) * u_px

    mat_w = inner_w + pad_l + pad_r
    mat_h = inner_h + pad_y * 2.0

    # Optional superscript / subscript right after closing bracket
    script_fs = max(11, int(round(font_size * 0.68)))
    sup_im = (
        render_latex_qimage(sup_tex, font_size=script_fs, color=color, dpi=dpi)
        if sup_tex
        else None
    )
    sub_im = (
        render_latex_qimage(sub_tex, font_size=script_fs, color=color, dpi=dpi)
        if sub_tex
        else None
    )
    script_w = 0.0
    if sup_im is not None:
        script_w = max(script_w, float(sup_im.width()) + 4.0 * u_px)
    if sub_im is not None:
        script_w = max(script_w, float(sub_im.width()) + 4.0 * u_px)
    extra_top = float(sup_im.height()) * 0.34 if sup_im is not None else 0.0
    extra_bot = float(sub_im.height()) * 0.34 if sub_im is not None else 0.0

    margin = max(4.0, 5.0 * u_px)
    total_w = int(math.ceil(mat_w + script_w + margin * 2.0))
    total_h = int(math.ceil(mat_h + extra_top + extra_bot + margin * 2.0))

    canvas = QtGui.QImage(total_w, total_h, QtGui.QImage.Format_ARGB32_Premultiplied)
    canvas.fill(QtCore.Qt.transparent)
    p = QtGui.QPainter(canvas)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    p.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)

    x0 = margin
    y0 = margin + extra_top
    _draw_math_delimiters(
        p,
        x0,
        y0,
        mat_w,
        mat_h,
        brackets=brackets,
        color=color,
        stroke_w=3.6 * u_px,
        hook=14.0 * u_px,
    )

    # Vertical dividers for augmented matrices (e.g. \begin{array}{cc|c})
    if vdividers:
        div_pen = QtGui.QPen(
            _qcol(color, 0.72), max(1.6, 2.2 * u_px), QtCore.Qt.SolidLine
        )
        p.setPen(div_pen)
        cx_acc = x0 + pad_l
        for c_i in range(n_cols):
            cx_acc += col_w[c_i]
            if (c_i + 1) in vdividers and (c_i + 1) < n_cols:
                dx = cx_acc + col_gap * 0.5
                p.drawLine(
                    QtCore.QPointF(dx, y0 + pad_y * 0.45),
                    QtCore.QPointF(dx, y0 + mat_h - pad_y * 0.45),
                )
            cx_acc += col_gap

    # Horizontal dividers for block matrices (e.g. \hline inside \begin{array})
    if hdividers:
        hpen = QtGui.QPen(_qcol(color, 0.72), max(1.6, 2.2 * u_px), QtCore.Qt.SolidLine)
        p.setPen(hpen)
        ry_acc = y0 + pad_y
        for r_i in range(n_rows):
            ry_acc += row_h[r_i]
            if (r_i + 1) in hdividers and (r_i + 1) < n_rows:
                hy = ry_acc + row_gap * 0.5
                p.drawLine(
                    QtCore.QPointF(x0 + pad_l * 0.65, hy),
                    QtCore.QPointF(x0 + mat_w - pad_r * 0.65, hy),
                )
            ry_acc += row_gap

    ry = y0 + pad_y
    for r_i, row_out in enumerate(cell_imgs):
        rx = x0 + pad_l
        for c_i, (im, w, h) in enumerate(row_out):
            if im is not None:
                if col_aligns and c_i < len(col_aligns):
                    c_align = col_aligns[c_i]
                elif env_name == "cases":
                    c_align = "left"
                elif env_name == "aligned":
                    c_align = "right" if (c_i % 2 == 0) else "left"
                else:
                    c_align = "center"

                if c_align == "left":
                    cx = rx
                elif c_align == "right":
                    cx = rx + (col_w[c_i] - w)
                else:
                    cx = rx + (col_w[c_i] - w) * 0.5
                cy = ry + (row_h[r_i] - h) * 0.5
                p.drawImage(QtCore.QRectF(cx, cy, w, h), im)
            rx += col_w[c_i] + col_gap
        ry += row_h[r_i] + row_gap

    sx = x0 + mat_w + 3.0 * u_px
    if sup_im is not None:
        p.drawImage(QtCore.QPointF(sx, margin), sup_im)
    if sub_im is not None:
        p.drawImage(
            QtCore.QPointF(sx, y0 + mat_h - float(sub_im.height()) * 0.66), sub_im
        )

    p.end()
    axis_y = y0 + mat_h * 0.5
    return canvas, axis_y


def _render_brace_token(
    tok: Mapping[str, Any],
    *,
    font_size: int,
    color: str,
    dpi: int,
) -> tuple[Any, float]:
    """Render ``\\underbrace{expr}_{label}`` or ``\\overbrace{expr}^{label}`` cleanly."""
    from qtpy import QtCore, QtGui

    side = str(tok.get("side") or "bottom")
    u_px = (float(dpi) / 200.0) * (float(font_size) / 26.0)
    expr_im, expr_axis = _render_latex_with_axis(
        str(tok["expr"]), font_size=font_size, color=color, dpi=dpi
    )
    lbl_tex = str(tok.get("label") or "").strip()
    lbl_im = (
        render_latex_qimage(
            lbl_tex,
            font_size=max(11, int(round(font_size * 0.66))),
            color=color,
            dpi=dpi,
        )
        if lbl_tex
        else None
    )

    ew, eh = float(expr_im.width()), float(expr_im.height())
    lw = float(lbl_im.width()) if lbl_im is not None else 0.0
    lh = float(lbl_im.height()) if lbl_im is not None else 0.0
    brace_gap = 6.0 * u_px
    brace_depth = 16.0 * u_px
    lbl_gap = 6.0 * u_px if lbl_im is not None else 0.0
    pad = 4.0 * u_px

    total_w = int(math.ceil(max(ew, lw) + pad * 2.0))
    total_h = int(math.ceil(eh + brace_gap + brace_depth + lbl_gap + lh + pad * 2.0))
    canvas = QtGui.QImage(total_w, total_h, QtGui.QImage.Format_ARGB32_Premultiplied)
    canvas.fill(QtCore.Qt.transparent)
    p = QtGui.QPainter(canvas)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    p.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)

    cx = total_w * 0.5
    ex0 = cx - ew * 0.5
    half_w = max(14.0 * u_px, ew * 0.48)
    if side == "top":
        ey0 = pad + lh + lbl_gap + brace_depth + brace_gap
        by = ey0 - brace_gap
        tip_y = by - brace_depth
        mid_y = by - brace_depth * 0.5
        if lbl_im is not None:
            p.drawImage(QtCore.QPointF(cx - lw * 0.5, pad), lbl_im)
    else:
        ey0 = pad
        by = ey0 + eh + brace_gap
        tip_y = by + brace_depth
        mid_y = by + brace_depth * 0.5
        if lbl_im is not None:
            p.drawImage(QtCore.QPointF(cx - lw * 0.5, tip_y + lbl_gap), lbl_im)

    p.drawImage(QtCore.QPointF(ex0, ey0), expr_im)
    path = QtGui.QPainterPath()
    path.moveTo(cx, tip_y)
    path.cubicTo(cx - half_w * 0.14, mid_y, cx - half_w * 0.86, mid_y, cx - half_w, by)
    path.moveTo(cx, tip_y)
    path.cubicTo(cx + half_w * 0.14, mid_y, cx + half_w * 0.86, mid_y, cx + half_w, by)
    p.setPen(
        QtGui.QPen(
            _qcol(color, 0.90),
            max(1.6, 2.8 * u_px),
            QtCore.Qt.SolidLine,
            QtCore.Qt.RoundCap,
            QtCore.Qt.RoundJoin,
        )
    )
    p.setBrush(QtCore.Qt.NoBrush)
    p.drawPath(path)
    p.end()
    return canvas, ey0 + expr_axis


def _render_labeled_arrow_token(
    tok: Mapping[str, Any],
    *,
    font_size: int,
    color: str,
    dpi: int,
) -> tuple[Any, float]:
    """Render ``\\xrightarrow[sub]{sup}``, ``\\xleftarrow``, or ``\\xleftrightarrow`` with real labels."""
    from qtpy import QtCore, QtGui

    u_px = (float(dpi) / 200.0) * (float(font_size) / 26.0)
    lbl_fs = max(11, int(round(font_size * 0.66)))
    sup_tex = str(tok.get("sup") or "").strip()
    sub_tex = str(tok.get("sub") or "").strip()
    sup_im = (
        render_latex_qimage(sup_tex, font_size=lbl_fs, color=color, dpi=dpi)
        if sup_tex
        else None
    )
    sub_im = (
        render_latex_qimage(sub_tex, font_size=lbl_fs, color=color, dpi=dpi)
        if sub_tex
        else None
    )

    sup_w = float(sup_im.width()) if sup_im is not None else 0.0
    sup_h = float(sup_im.height()) if sup_im is not None else 0.0
    sub_w = float(sub_im.width()) if sub_im is not None else 0.0
    sub_h = float(sub_im.height()) if sub_im is not None else 0.0

    shaft_w = max(56.0 * u_px, max(sup_w, sub_w) + 26.0 * u_px)
    gap = 6.0 * u_px
    head_len = 11.0 * u_px
    head_half = 6.0 * u_px
    pad = 5.0 * u_px

    above = max(head_half + 4.0 * u_px, sup_h + gap + 4.0 * u_px)
    below = max(head_half + 4.0 * u_px, sub_h + gap + 4.0 * u_px)
    total_w = int(math.ceil(shaft_w + pad * 2.0))
    total_h = int(math.ceil(above + below + pad * 2.0))
    axis_y = pad + above

    canvas = QtGui.QImage(total_w, total_h, QtGui.QImage.Format_ARGB32_Premultiplied)
    canvas.fill(QtCore.Qt.transparent)
    p = QtGui.QPainter(canvas)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    p.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)

    x0 = pad
    x1 = pad + shaft_w
    direction = str(tok.get("dir") or "right")
    sx0 = x0 + (head_len * 0.65 if direction in ("left", "both") else 0.0)
    sx1 = x1 - (head_len * 0.65 if direction in ("right", "both") else 0.0)
    col_q = _qcol(color, 0.96)
    p.setPen(
        QtGui.QPen(
            col_q,
            max(1.8, 3.0 * u_px),
            QtCore.Qt.SolidLine,
            QtCore.Qt.RoundCap,
            QtCore.Qt.RoundJoin,
        )
    )
    p.drawLine(QtCore.QPointF(sx0, axis_y), QtCore.QPointF(sx1, axis_y))
    p.setPen(QtCore.Qt.NoPen)
    p.setBrush(col_q)
    if direction in ("right", "both"):
        p.drawPolygon(
            QtGui.QPolygonF(
                [
                    QtCore.QPointF(x1, axis_y),
                    QtCore.QPointF(x1 - head_len, axis_y - head_half),
                    QtCore.QPointF(x1 - head_len, axis_y + head_half),
                ]
            )
        )
    if direction in ("left", "both"):
        p.drawPolygon(
            QtGui.QPolygonF(
                [
                    QtCore.QPointF(x0, axis_y),
                    QtCore.QPointF(x0 + head_len, axis_y - head_half),
                    QtCore.QPointF(x0 + head_len, axis_y + head_half),
                ]
            )
        )

    cx = total_w * 0.5
    if sup_im is not None:
        p.drawImage(QtCore.QPointF(cx - sup_w * 0.5, axis_y - gap - sup_h), sup_im)
    if sub_im is not None:
        p.drawImage(QtCore.QPointF(cx - sub_w * 0.5, axis_y + gap), sub_im)
    p.end()
    return canvas, axis_y


def _render_stacked_token(
    tok: Mapping[str, Any],
    *,
    font_size: int,
    color: str,
    dpi: int,
) -> tuple[Any, float]:
    """Render ``\\overset{top}{base}``, ``\\underset{bot}{base}``, or ``\\stackrel``."""
    from qtpy import QtCore, QtGui

    u_px = (float(dpi) / 200.0) * (float(font_size) / 26.0)
    lbl_fs = max(11, int(round(font_size * 0.66)))
    base_im, base_axis = _render_latex_with_axis(
        str(tok["base"]), font_size=font_size, color=color, dpi=dpi
    )
    top_tex = str(tok.get("top") or "").strip()
    bot_tex = str(tok.get("bot") or "").strip()
    top_im = (
        render_latex_qimage(top_tex, font_size=lbl_fs, color=color, dpi=dpi)
        if top_tex
        else None
    )
    bot_im = (
        render_latex_qimage(bot_tex, font_size=lbl_fs, color=color, dpi=dpi)
        if bot_tex
        else None
    )
    bw, bh = float(base_im.width()), float(base_im.height())
    tw = float(top_im.width()) if top_im is not None else 0.0
    th = float(top_im.height()) if top_im is not None else 0.0
    dw = float(bot_im.width()) if bot_im is not None else 0.0
    dh = float(bot_im.height()) if bot_im is not None else 0.0
    gap = 4.0 * u_px
    pad = 3.0 * u_px

    top_off = (th + gap) if top_im is not None else 0.0
    bot_off = (dh + gap) if bot_im is not None else 0.0
    total_w = int(math.ceil(max(bw, tw, dw) + pad * 2.0))
    total_h = int(math.ceil(top_off + bh + bot_off + pad * 2.0))
    canvas = QtGui.QImage(total_w, total_h, QtGui.QImage.Format_ARGB32_Premultiplied)
    canvas.fill(QtCore.Qt.transparent)
    p = QtGui.QPainter(canvas)
    p.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)
    cx = total_w * 0.5
    if top_im is not None:
        p.drawImage(QtCore.QPointF(cx - tw * 0.5, pad), top_im)
    p.drawImage(QtCore.QPointF(cx - bw * 0.5, pad + top_off), base_im)
    if bot_im is not None:
        p.drawImage(QtCore.QPointF(cx - dw * 0.5, pad + top_off + bh + gap), bot_im)
    p.end()
    return canvas, pad + top_off + base_axis


def _render_boxed_token(
    tok: Mapping[str, Any],
    *,
    font_size: int,
    color: str,
    dpi: int,
) -> tuple[Any, float]:
    """Render ``\\boxed{expr}`` inside a sleek rounded highlight frame."""
    from qtpy import QtCore, QtGui

    u_px = (float(dpi) / 200.0) * (float(font_size) / 26.0)
    expr_im, expr_axis = _render_latex_with_axis(
        str(tok["expr"]), font_size=font_size, color=color, dpi=dpi
    )
    pad_x = 12.0 * u_px
    pad_y = 8.0 * u_px
    margin = 3.0 * u_px
    ew, eh = float(expr_im.width()), float(expr_im.height())
    total_w = int(math.ceil(ew + (pad_x + margin) * 2.0))
    total_h = int(math.ceil(eh + (pad_y + margin) * 2.0))
    canvas = QtGui.QImage(total_w, total_h, QtGui.QImage.Format_ARGB32_Premultiplied)
    canvas.fill(QtCore.Qt.transparent)
    p = QtGui.QPainter(canvas)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    p.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)
    box = QtCore.QRectF(margin, margin, total_w - margin * 2.0, total_h - margin * 2.0)
    p.setBrush(_qcol(color, 0.10))
    p.setPen(QtGui.QPen(_qcol(color, 0.92), max(1.8, 2.8 * u_px)))
    p.drawRoundedRect(box, 7.0 * u_px, 7.0 * u_px)
    p.drawImage(QtCore.QPointF(margin + pad_x, margin + pad_y), expr_im)
    p.end()
    return canvas, margin + pad_y + expr_axis


_COMPOSITE_TEX_TRIGGERS: tuple[str, ...] = (
    r"\begin{",
    r"\underbrace",
    r"\overbrace",
    r"\xrightarrow",
    r"\xleftarrow",
    r"\xleftrightarrow",
    r"\overset",
    r"\underset",
    r"\stackrel",
    r"\boxed",
    r"\triangleq",
)


def _render_latex_with_axis(
    tex: str,
    *,
    font_size: int,
    color: str,
    dpi: int,
) -> tuple[Any, float]:
    """Render arbitrary LaTeX (including matrices/cases/arrows/braces/boxed) -> ``(QImage, axis_y)``."""
    raw = str(tex or "").strip()
    if raw.startswith("$") and raw.endswith("$") and raw.count("$") == 2:
        raw = raw[1:-1].strip()

    needs_composite = any(trig in raw for trig in _COMPOSITE_TEX_TRIGGERS)
    if not needs_composite:
        im = _render_simple_latex_qimage(raw, font_size=font_size, color=color, dpi=dpi)
        return im, float(im.height()) * 0.5

    raw = re.sub(r"\\triangleq(?![A-Za-z])", r"\\stackrel{\\Delta}{=}", raw)
    tokens = _parse_composite_latex_tokens(raw)
    if len(tokens) == 1 and tokens[0]["kind"] == "tex":
        im = _render_simple_latex_qimage(
            tokens[0]["tex"], font_size=font_size, color=color, dpi=dpi
        )
        return im, float(im.height()) * 0.5

    from qtpy import QtCore, QtGui

    u_px = (float(dpi) / 200.0) * (float(font_size) / 26.0)
    rendered: list[tuple[Any, float]] = []
    for tok in tokens:
        kind = tok["kind"]
        if kind == "env":
            rendered.append(
                _render_matrix_env_token(tok, font_size=font_size, color=color, dpi=dpi)
            )
        elif kind == "brace":
            rendered.append(
                _render_brace_token(tok, font_size=font_size, color=color, dpi=dpi)
            )
        elif kind == "xarrow":
            rendered.append(
                _render_labeled_arrow_token(
                    tok, font_size=font_size, color=color, dpi=dpi
                )
            )
        elif kind == "stacked":
            rendered.append(
                _render_stacked_token(tok, font_size=font_size, color=color, dpi=dpi)
            )
        elif kind == "boxed":
            rendered.append(
                _render_boxed_token(tok, font_size=font_size, color=color, dpi=dpi)
            )
        else:
            im = _render_simple_latex_qimage(
                tok["tex"], font_size=font_size, color=color, dpi=dpi
            )
            rendered.append((im, float(im.height()) * 0.5))

    if len(rendered) == 1:
        return rendered[0]

    tok_gap = 6.0 * u_px
    adj_env_gap = 14.0 * u_px
    spaced_kinds = {"xarrow", "stacked", "boxed"}
    gaps = [
        (
            adj_env_gap
            if (
                (tokens[idx]["kind"] == "env" and tokens[idx + 1]["kind"] == "env")
                or tokens[idx]["kind"] in spaced_kinds
                or tokens[idx + 1]["kind"] in spaced_kinds
            )
            else tok_gap
        )
        for idx in range(len(rendered) - 1)
    ]
    max_above = max(axis for _im, axis in rendered)
    max_below = max(float(im.height()) - axis for im, axis in rendered)
    total_w = int(math.ceil(sum(float(im.width()) for im, _ in rendered) + sum(gaps)))
    total_h = int(math.ceil(max_above + max_below))
    canvas = QtGui.QImage(
        max(1, total_w), max(1, total_h), QtGui.QImage.Format_ARGB32_Premultiplied
    )
    canvas.fill(QtCore.Qt.transparent)
    p = QtGui.QPainter(canvas)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    p.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)

    cx = 0.0
    for idx, (im, axis) in enumerate(rendered):
        p.drawImage(QtCore.QPointF(cx, max_above - axis), im)
        cx += float(im.width()) + (gaps[idx] if idx < len(gaps) else 0.0)
    p.end()
    return canvas, max_above


def _collect_simple_tex_fragments(tex: str) -> list[str]:
    """Recursively decompose a composite LaTeX string into Matplotlib leaf fragments."""
    raw = str(tex or "").strip()
    if raw.startswith("$") and raw.endswith("$") and raw.count("$") == 2:
        raw = raw[1:-1].strip()
    if not raw:
        return []
    if not any(trig in raw for trig in _COMPOSITE_TEX_TRIGGERS):
        return [raw]
    raw = re.sub(r"\\triangleq(?![A-Za-z])", r"\\stackrel{\\Delta}{=}", raw)
    out: list[str] = []
    for tok in _parse_composite_latex_tokens(raw):
        kind = tok["kind"]
        if kind == "tex":
            if tok["tex"].strip():
                out.append(tok["tex"].strip())
        elif kind == "env":
            for row in tok["rows"]:
                for cell in row:
                    if cell.strip():
                        out.extend(_collect_simple_tex_fragments(cell))
            for k in ("sup", "sub"):
                if str(tok.get(k) or "").strip():
                    out.extend(_collect_simple_tex_fragments(str(tok[k])))
        elif kind in ("brace", "boxed"):
            out.extend(_collect_simple_tex_fragments(str(tok.get("expr") or "")))
            if str(tok.get("label") or "").strip():
                out.extend(_collect_simple_tex_fragments(str(tok["label"])))
        elif kind == "xarrow":
            for k in ("sup", "sub"):
                if str(tok.get(k) or "").strip():
                    out.extend(_collect_simple_tex_fragments(str(tok[k])))
        elif kind == "stacked":
            for k in ("base", "top", "bot"):
                if str(tok.get(k) or "").strip():
                    out.extend(_collect_simple_tex_fragments(str(tok[k])))
    return out


def check_latex_expression(tex: str) -> dict[str, Any]:
    """Validate that a LaTeX equation parses cleanly in STIX mathtext without fallback."""
    fragments = _collect_simple_tex_fragments(tex)
    if not fragments:
        return {"ok": True, "used_fallback": False, "fragments": 0, "error": ""}
    try:
        mpl_dir = Path(tempfile.gettempdir()) / "annolid_mpl_cache"
        mpl_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("MPLCONFIGDIR", str(mpl_dir))
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib.mathtext import MathTextParser

        matplotlib.rcParams["mathtext.fontset"] = "stix"
        parser = MathTextParser("path")
    except ImportError:
        return {
            "ok": True,
            "used_fallback": True,
            "fragments": len(fragments),
            "error": "matplotlib not installed; using Qt Unicode fallback",
        }

    for frag in fragments:
        clean = _normalize_mathtext_for_mpl(frag)
        try:
            parser.parse(clean)
        except Exception as exc:
            return {
                "ok": False,
                "used_fallback": True,
                "fragments": len(fragments),
                "error": f"LaTeX fragment {frag!r} failed STIX parse: {str(exc).splitlines()[0]}",
            }
    return {
        "ok": True,
        "used_fallback": False,
        "fragments": len(fragments),
        "error": "",
    }


def render_latex_qimage(
    tex: str,
    *,
    font_size: int = 26,
    color: str = _DEFAULT_TEXT_COLOR,
    dpi: int = 200,
):
    """Render a LaTeX math string (including matrices/cases/aligned/underbrace) to a cached ARGB ``QImage``.

    Supports native STIX mathtext expressions as well as ``\\begin{bmatrix}``,
    ``\\begin{pmatrix}``, ``\\begin{vmatrix}``, ``\\begin{Vmatrix}``,
    ``\\begin{Bmatrix}``, ``\\begin{matrix}``, ``\\begin{smallmatrix}``,
    ``\\begin{cases}``, ``\\begin{aligned}``, augmented ``\\begin{array}``,
    and ``\\underbrace{...}_{...}``. Imports ``matplotlib`` lazily and falls
    back gracefully to pure-Qt typography if ``matplotlib`` is absent.
    """
    key = (str(tex), int(font_size), str(color), int(dpi))
    cached = _LATEX_CACHE.get(key)
    if cached is not None:
        _LATEX_CACHE.move_to_end(key)
        return cached

    img, _axis = _render_latex_with_axis(
        str(tex), font_size=int(font_size), color=str(color), dpi=int(dpi)
    )
    _LATEX_CACHE[key] = img
    _LATEX_CACHE.move_to_end(key)
    while len(_LATEX_CACHE) > _LATEX_CACHE_MAX_SIZE:
        _LATEX_CACHE.popitem(last=False)
    return img


def draw_latex(
    p,
    x: float,
    y: float,
    tex: str,
    *,
    font_size: int = 24,
    color: str = _DEFAULT_TEXT_COLOR,
    dpi: int = 200,
    align: str = "center",
    alpha: float = 1.0,
    max_width: float | None = None,
    max_height: float | None = None,
    scale: float = 0.60,
):
    """Draw a cached publication-grade LaTeX equation or matrix centered/aligned at ``(x, y)``."""
    from qtpy import QtCore, QtGui

    if alpha <= 0.01:
        return QtCore.QRectF(x, y, 0.0, 0.0)
    img = render_latex_qimage(tex, font_size=font_size, color=color, dpi=dpi)
    dw = float(img.width()) * float(scale)
    dh = float(img.height()) * float(scale)
    fit = 1.0
    if max_width is not None and dw > float(max_width) and dw > 1e-3:
        fit = min(fit, float(max_width) / dw)
    if max_height is not None and dh > float(max_height) and dh > 1e-3:
        fit = min(fit, float(max_height) / dh)
    dw *= fit
    dh *= fit

    if align == "left":
        rx = float(x)
    elif align == "right":
        rx = float(x) - dw
    else:
        rx = float(x) - dw * 0.5
    ry = float(y) - dh * 0.5
    target = QtCore.QRectF(rx, ry, dw, dh)
    p.save()
    p.setRenderHint(QtGui.QPainter.SmoothPixmapTransform, True)
    p.setOpacity(p.opacity() * _clamp01(alpha))
    p.drawImage(target, img)
    p.restore()
    return target


def draw_latex_matrix(
    p,
    cx: float,
    cy: float,
    rows: Sequence[Sequence[str | tuple[str, str]]],
    *,
    font_size: int = 22,
    color: str = _DEFAULT_TEXT_COLOR,
    bracket_color: str = _DEFAULT_SUBTEXT_COLOR,
    brackets: str = "square",
    col_gap: float = 28.0,
    row_gap: float = 14.0,
    alpha: float = 1.0,
    scale: float = 0.58,
    max_width: float | None = None,
    max_height: float | None = None,
    cell_align: str = "center",
    vdividers: Sequence[int] = (),
):
    """Draw a crisp 2D matrix with vector delimiters and individually colorable LaTeX cells."""
    from qtpy import QtCore, QtGui

    if alpha <= 0.01 or not rows:
        return QtCore.QRectF(cx, cy, 0.0, 0.0)
    n_rows = len(rows)
    n_cols = max(len(r) for r in rows)
    imgs: list[list[tuple[Any, float, float]]] = []
    col_w = [0.0] * n_cols
    row_h = [0.0] * n_rows

    for r_i, row in enumerate(rows):
        row_imgs: list[tuple[Any, float, float]] = []
        for c_i, cell in enumerate(row):
            if isinstance(cell, tuple):
                c_tex, c_col = cell[0], cell[1]
            else:
                c_tex, c_col = str(cell), color
            im = render_latex_qimage(c_tex, font_size=font_size, color=c_col)
            w = float(im.width()) * scale
            h = float(im.height()) * scale
            row_imgs.append((im, w, h))
            col_w[c_i] = max(col_w[c_i], w)
            row_h[r_i] = max(row_h[r_i], h)
        imgs.append(row_imgs)

    inner_w = sum(col_w) + col_gap * max(0, n_cols - 1)
    inner_h = sum(row_h) + row_gap * max(0, n_rows - 1)
    pad_x = 18.0 if brackets != "none" else 6.0
    pad_y = 10.0 if brackets != "none" else 4.0
    raw_w = inner_w + pad_x * 2.0
    raw_h = inner_h + pad_y * 2.0

    fit = 1.0
    if max_width is not None and raw_w > float(max_width) and raw_w > 1e-3:
        fit = min(fit, float(max_width) / raw_w)
    if max_height is not None and raw_h > float(max_height) and raw_h > 1e-3:
        fit = min(fit, float(max_height) / raw_h)

    col_w = [w * fit for w in col_w]
    row_h = [h * fit for h in row_h]
    c_gap = col_gap * fit
    r_gap = row_gap * fit
    px = pad_x * fit
    py = pad_y * fit
    total_w = raw_w * fit
    total_h = raw_h * fit
    x0 = cx - total_w * 0.5
    y0 = cy - total_h * 0.5

    p.save()
    p.setRenderHint(QtGui.QPainter.SmoothPixmapTransform, True)
    p.setOpacity(p.opacity() * _clamp01(alpha))
    _draw_math_delimiters(
        p,
        x0,
        y0,
        total_w,
        total_h,
        brackets=brackets,
        color=bracket_color,
        stroke_w=max(1.6, 2.8 * fit),
        hook=max(7.0, 11.0 * fit),
    )

    if vdividers:
        p.setPen(
            QtGui.QPen(
                _qcol(bracket_color, 0.72), max(1.4, 2.0 * fit), QtCore.Qt.SolidLine
            )
        )
        cx_acc = x0 + px
        for c_i in range(n_cols):
            cx_acc += col_w[c_i]
            if (c_i + 1) in vdividers and (c_i + 1) < n_cols:
                dx = cx_acc + c_gap * 0.5
                p.drawLine(
                    QtCore.QPointF(dx, y0 + py * 0.45),
                    QtCore.QPointF(dx, y0 + total_h - py * 0.45),
                )
            cx_acc += c_gap

    # Cells
    ry = y0 + py
    for r_i, row_imgs in enumerate(imgs):
        rx = x0 + px
        for c_i, (im, raw_cw, raw_ch) in enumerate(row_imgs):
            w = raw_cw * fit
            h = raw_ch * fit
            if cell_align == "left":
                cell_x = rx
            elif cell_align == "right":
                cell_x = rx + (col_w[c_i] - w)
            else:
                cell_x = rx + (col_w[c_i] - w) * 0.5
            cell_y = ry + (row_h[r_i] - h) * 0.5
            p.drawImage(QtCore.QRectF(cell_x, cell_y, w, h), im)
            rx += col_w[c_i] + c_gap
        ry += row_h[r_i] + r_gap
    p.restore()
    return QtCore.QRectF(x0, y0, total_w, total_h)


__all__ = [
    "check_latex_expression",
    "draw_latex",
    "draw_latex_matrix",
    "render_latex_qimage",
]
