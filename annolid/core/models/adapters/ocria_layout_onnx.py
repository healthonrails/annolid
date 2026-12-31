"""Native ONNX Runtime LayoutNet engine (``tablenet.onnx``) for OCRia-nano-1.

Runs ``llamaindex/OCRia-nano-1``'s joint table-structure and layout-block
transformer + CNN model (``tablenet.onnx``) directly on ONNX Runtime:

- Detects table boundaries, cells, rows, columns, header rows, and spanning
  cells (``rowspan`` / ``colspan``).
- Classifies text lines and reading-order blocks into 13 semantic layout
  classes (``Title``, ``Heading``, ``Text``, ``List``, ``Table``, ``Caption``,
  ``Footnote``, ``Code``, ``Formula``, ``KeyValue``, ``FigureText``,
  ``PageHeader``, ``PageFooter``).

Feature engineering and grid decoding align with LlamaIndex's Apache-2.0
``run-llama/liteparse`` reference (``crates/liteparse/src/table_model/``).
ONNX Runtime is imported lazily so lean ``annolid[gui]`` installs remain
unaffected.
"""

from __future__ import annotations

import math
from pathlib import Path
import re
from statistics import median
from typing import Any, Sequence

import cv2
import numpy as np

from annolid.domain.ocr import (
    OCRIA_LAYOUT_CLASSES,
    OCRLayoutBlock,
    OCRLine,
    OCRTable,
    OCRTableCell,
)

LAYOUT_MODEL_FILE = "tablenet.onnx"
IMG_SIDE = 1024
MAX_LAYOUT_UNITS = 1500
N_FOURIER = 8
FEAT_DIM_FULL = 21 + 4 * N_FOURIER + 8 + 5 + 2  # 68

_NUM_RE = re.compile(r"^[\s(\[$€£¥+\-–−±<>≤≥~]*[\d.,]+[%)\]*†‡§a-zA-Z]*$")
_CAPTION_RE = re.compile(
    r"^\s*(?:tables?|tab\.|figures?|fig\.|exhibits?|charts?|sources?|notes?)\b",
    re.IGNORECASE,
)


def _create_layout_session(model_path: Path, *, threads: int = 0) -> Any:
    try:
        import onnxruntime as ort  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "ONNX Runtime is required for OCRia-nano-1 LayoutNet (`tablenet.onnx`). "
            'Install it with `pip install "annolid[onnx]"`.'
        ) from exc
    opts = ort.SessionOptions()
    if int(threads or 0) > 0:
        opts.intra_op_num_threads = int(threads)
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if hasattr(opts, "log_severity_level"):
        opts.log_severity_level = 3
    return ort.InferenceSession(
        str(model_path),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )


# ---------------------------------------------------------------------------
# Ruling-line detection & feature construction
# ---------------------------------------------------------------------------


def detect_ruling_lines(
    gray: np.ndarray,
    *,
    scale_px_per_unit: float = 1.0,
    max_thickness_px: float | None = None,
) -> tuple[list[tuple[float, float, float]], list[tuple[float, float, float]]]:
    """Detect horizontal ``(y, x0, x1)`` and vertical ``(x, y0, y1)`` ruling lines.

    Dark pixels (``< 170``) are opened with long thin 1D kernels (length >= 3%
    of page side, floor 15 px) and filtered to strokes <= ``max_thickness_px``
    (default ``max(2.5, 2.5 * scale_px_per_unit)``).
    """
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape[:2]
    if h < 4 or w < 4:
        return [], []

    ink = (gray < 170).astype(np.uint8) * 255
    scale = max(1e-6, float(scale_px_per_unit))
    max_thick = (
        float(max_thickness_px)
        if max_thickness_px is not None
        else max(2.5, 2.5 * scale)
    )

    lh = max(15, int(w * 0.03))
    lv = max(15, int(h * 0.03))
    h_rules: list[tuple[float, float, float]] = []
    v_rules: list[tuple[float, float, float]] = []

    if lh < w:
        h_mask = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, lh), dtype=np.uint8))
        n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(h_mask, connectivity=8)
        for lbl in range(1, int(n_lbl)):
            ch = float(stats[lbl, cv2.CC_STAT_HEIGHT])
            cw = float(stats[lbl, cv2.CC_STAT_WIDTH])
            if ch <= max_thick and cw >= lh:
                x0 = float(stats[lbl, cv2.CC_STAT_LEFT]) / scale
                x1 = (
                    float(stats[lbl, cv2.CC_STAT_LEFT] + stats[lbl, cv2.CC_STAT_WIDTH])
                    / scale
                )
                y_mid = (float(stats[lbl, cv2.CC_STAT_TOP]) + 0.5 * ch) / scale
                h_rules.append((y_mid, x0, x1))

    if lv < h:
        v_mask = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((lv, 1), dtype=np.uint8))
        n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(v_mask, connectivity=8)
        for lbl in range(1, int(n_lbl)):
            cw = float(stats[lbl, cv2.CC_STAT_WIDTH])
            ch = float(stats[lbl, cv2.CC_STAT_HEIGHT])
            if cw <= max_thick and ch >= lv:
                y0 = float(stats[lbl, cv2.CC_STAT_TOP]) / scale
                y1 = (
                    float(stats[lbl, cv2.CC_STAT_TOP] + stats[lbl, cv2.CC_STAT_HEIGHT])
                    / scale
                )
                x_mid = (float(stats[lbl, cv2.CC_STAT_LEFT]) + 0.5 * cw) / scale
                v_rules.append((x_mid, y0, y1))

    return h_rules, v_rules


def _build_unit_and_pair_features(
    lines: Sequence[OCRLine],
    page_w: float,
    page_h: float,
    h_rules: Sequence[tuple[float, float, float]],
    v_rules: Sequence[tuple[float, float, float]],
) -> tuple[np.ndarray, np.ndarray]:
    n = len(lines)
    w_pg = max(1.0, float(page_w))
    h_pg = max(1.0, float(page_h))
    feats = np.zeros((n, FEAT_DIM_FULL), dtype=np.float32)
    pairf = np.zeros((n, n, 2), dtype=np.float32)
    if n == 0:
        return feats, pairf

    boxes = np.array([ln.bbox for ln in lines], dtype=np.float32)
    hs = np.maximum(0.5, boxes[:, 3] - boxes[:, 1])
    hm = float(np.median(hs)) if n > 0 else 10.0
    mids_y = 0.5 * (boxes[:, 1] + boxes[:, 3])
    mids_x = 0.5 * (boxes[:, 0] + boxes[:, 2])

    # Unit-level ruling-line proximity features [N, 4]
    rule_f = np.zeros((n, 4), dtype=np.float32)
    for i in range(n):
        b0, b1, b2, b3 = boxes[i]
        hh = float(hs[i])
        for ry, rx0, rx1 in h_rules:
            if min(b2, rx1) - max(b0, rx0) > 0.0:
                above = b1 - ry
                below = ry - b3
                if -0.3 * hh <= above < 1.5 * hh:
                    rule_f[i, 0] = 1.0
                if -0.3 * hh <= below < 1.5 * hh:
                    rule_f[i, 1] = 1.0
        for rx, ry0, ry1 in v_rules:
            if min(b3, ry1) - max(b1, ry0) > 0.0:
                left = b0 - rx
                right = rx - b2
                if -0.3 * hh <= left < 2.0 * hh:
                    rule_f[i, 2] = 1.0
                if -0.3 * hh <= right < 2.0 * hh:
                    rule_f[i, 3] = 1.0

    # Pairwise ruling-line counts strictly between centers [N, N, 2]
    if h_rules:
        h_arr = np.array(h_rules, dtype=np.float32)  # [R, 3] (y, x0, x1)
        h_cov = (h_arr[None, :, 1] <= boxes[:, None, 2]) & (
            h_arr[None, :, 2] >= boxes[:, None, 0]
        )  # [N, R]
        for i in range(n):
            for j in range(i + 1, n):
                lo, hi = (
                    (mids_y[i], mids_y[j])
                    if mids_y[i] <= mids_y[j]
                    else (mids_y[j], mids_y[i])
                )
                cnt = int(
                    np.count_nonzero(
                        (h_arr[:, 0] > lo) & (h_arr[:, 0] < hi) & h_cov[i] & h_cov[j]
                    )
                )
                val = min(3.0, float(cnt)) / 3.0
                pairf[i, j, 0] = val
                pairf[j, i, 0] = val

    if v_rules:
        v_arr = np.array(v_rules, dtype=np.float32)  # [R, 3] (x, y0, y1)
        v_cov = (v_arr[None, :, 1] <= boxes[:, None, 3]) & (
            v_arr[None, :, 2] >= boxes[:, None, 1]
        )  # [N, R]
        for i in range(n):
            for j in range(i + 1, n):
                lo, hi = (
                    (mids_x[i], mids_x[j])
                    if mids_x[i] <= mids_x[j]
                    else (mids_x[j], mids_x[i])
                )
                cnt = int(
                    np.count_nonzero(
                        (v_arr[:, 0] > lo) & (v_arr[:, 0] < hi) & v_cov[i] & v_cov[j]
                    )
                )
                val = min(3.0, float(cnt)) / 3.0
                pairf[i, j, 1] = val
                pairf[j, i, 1] = val

    fourier_freqs = np.array(
        [(2.0**q) * math.pi for q in range(N_FOURIER)], dtype=np.float32
    )

    for i, line in enumerate(lines):
        b0, b1, b2, b3 = (float(v) for v in boxes[i])
        hi = float(hs[i])
        same_row = np.abs(mids_y - mids_y[i]) < 0.5 * np.maximum(hs, hi)
        n_row = float(np.count_nonzero(same_row))

        gap_l = 20.0
        gap_r = 20.0
        left_mask = same_row & (boxes[:, 2] <= b0 + 0.5 * hi)
        left_mask[i] = False
        if np.any(left_mask):
            gap_l = min(20.0, (b0 - float(boxes[left_mask, 2].max())) / hm)
        right_mask = same_row & (boxes[:, 0] >= b2 - 0.5 * hi)
        right_mask[i] = False
        if np.any(right_mask):
            gap_r = min(20.0, (float(boxes[right_mask, 0].min()) - b2) / hm)

        cx = 0.5 * (b0 + b2) / w_pg
        cy = 0.5 * (b1 + b3) / h_pg
        # Faint OCR tokens are masked as opaque words matching upstream faint_mask.
        txt = ("x" * len(line.text.strip())) if line.faint else line.text
        n_chars = float(len(txt))
        n_alpha = float(sum(1 for ch in txt if ch.isalpha()))
        n_dig = float(sum(1 for ch in txt if ch.isdigit()))
        n_upper = float(sum(1 for ch in txt if ch.isupper()))
        n_words = float(len(txt.split()))
        numeric = 1.0 if bool(_NUM_RE.match(txt)) else 0.0
        endp = 1.0 if txt.rstrip().endswith((".", ":", ";", ",")) else 0.0

        feats[i, 0:21] = [
            cx,
            cy,
            (b2 - b0) / w_pg,
            (b3 - b1) / h_pg,
            b0 / w_pg,
            b2 / w_pg,
            b1 / h_pg,
            b3 / h_pg,
            hi / hm,
            math.log1p(n_chars) / 5.0,
            math.log1p(n_words) / 3.0,
            n_dig / max(1.0, n_chars),
            n_alpha / max(1.0, n_chars),
            n_upper / max(1.0, n_alpha),
            numeric,
            endp,
            math.log1p(n_row) / 3.0,
            gap_l / 20.0,
            gap_r / 20.0,
            0.0,
            0.0,
        ]
        k = 21
        for q_idx in range(N_FOURIER):
            fr = float(fourier_freqs[q_idx])
            feats[i, k] = math.sin(fr * cx)
            feats[i, k + 1] = math.cos(fr * cx)
            feats[i, k + 2] = math.sin(fr * cy)
            feats[i, k + 3] = math.cos(fr * cy)
            k += 4
        # 8 projection slots remain 0 when no LiteParse grid projection is attached.
        k += 8
        feats[i, k : k + 4] = rule_f[i]
        feats[i, k + 4] = 1.0
        k += 5
        feats[i, k] = -1.0
        feats[i, k + 1] = -1.0

    return feats, pairf


def _build_image_inputs(
    image_rgb: np.ndarray,
    lines: Sequence[OCRLine],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build ``image [1,1,1024,1024]``, ``boxes [1,N,4]``, and ``valid [1,2]``."""
    if image_rgb.ndim == 3:
        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    else:
        gray = image_rgb
    ih, iw = gray.shape[:2]
    scale = float(IMG_SIDE) / float(max(1, ih, iw))
    tw = max(1, min(IMG_SIDE, int(round(iw * scale))))
    th = max(1, min(IMG_SIDE, int(round(ih * scale))))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(gray, (tw, th), interpolation=interp)

    canvas = np.zeros((1, 1, IMG_SIDE, IMG_SIDE), dtype=np.float32)
    canvas[0, 0, :th, :tw] = (255.0 - resized.astype(np.float32)) / 255.0

    sx = float(tw) / float(max(1, iw) * IMG_SIDE)
    sy = float(th) / float(max(1, ih) * IMG_SIDE)
    boxes = np.zeros((1, len(lines), 4), dtype=np.float32)
    for idx, line in enumerate(lines):
        x0, y0, x1, y1 = line.bbox
        boxes[0, idx, 0] = max(0.0, min(1.0, float(x0) * sx))
        boxes[0, idx, 1] = max(0.0, min(1.0, float(y0) * sy))
        boxes[0, idx, 2] = max(0.0, min(1.0, float(x1) * sx))
        boxes[0, idx, 3] = max(0.0, min(1.0, float(y1) * sy))

    valid = np.array(
        [[float(tw) / float(IMG_SIDE), float(th) / float(IMG_SIDE)]], dtype=np.float32
    )
    return canvas, boxes, valid


# ---------------------------------------------------------------------------
# Linkage clustering & table/layout decoding
# ---------------------------------------------------------------------------


def _avg_link(mat: np.ndarray, thresh: float = 0.0) -> list[list[int]]:
    """Average-linkage clustering merging pairs while mean logit > ``thresh``."""
    n = int(mat.shape[0])
    if n == 0:
        return []
    groups: list[list[int]] = [[i] for i in range(n)]
    s = mat.astype(np.float64, copy=True)
    cnt = np.ones((n, n), dtype=np.float64)
    alive: list[int] = list(range(n))

    while len(alive) > 1:
        best_v = -math.inf
        best_pair: tuple[int, int] | None = None
        for idx_a, ga in enumerate(alive):
            for idx_b in range(idx_a + 1, len(alive)):
                gb = alive[idx_b]
                v = float(s[ga, gb] / cnt[ga, gb])
                if v > best_v:
                    best_v = v
                    best_pair = (ga, gb)
        if best_pair is None or best_v <= thresh:
            break
        ga, gb = best_pair
        groups[ga].extend(groups[gb])
        groups[gb] = []
        s[ga, :] += s[gb, :]
        s[:, ga] += s[:, gb]
        cnt[ga, :] += cnt[gb, :]
        cnt[:, ga] += cnt[:, gb]
        alive.remove(gb)

    return [sorted(groups[g]) for g in alive]


def _span_link(mat: np.ndarray) -> list[list[int]]:
    """Span-aware linkage for table rows and columns (supports spanning headers)."""
    n = int(mat.shape[0])
    if n <= 1:
        return [[0]] if n == 1 else []
    bridges: list[int] = []
    for i in range(n):
        nb = [j for j in range(n) if j != i and mat[i, j] > 0.0]
        if len(nb) < 2:
            continue
        tot = 0
        negc = 0
        for a in range(len(nb)):
            for b in range(a + 1, len(nb)):
                tot += 1
                if mat[nb[a], nb[b]] < -1.0:
                    negc += 1
        if tot > 0 and (negc / tot) > 0.3:
            bridges.append(i)

    bridge_set = set(bridges)
    core = [i for i in range(n) if i not in bridge_set]
    if not core:
        return _avg_link(mat, 0.0)
    sub = mat[np.ix_(core, core)]
    groups = [[core[idx] for idx in grp] for grp in _avg_link(sub, 0.0)]
    for i in bridges:
        means = [float(np.mean([mat[i, j] for j in grp])) for grp in groups]
        hits = [k for k, m in enumerate(means) if m > 0.0]
        if not hits:
            hits = [int(np.argmax(means))]
        for k in hits:
            groups[k].append(i)
    for grp in groups:
        grp.sort()
    return groups


def _bbox_of(
    lines: Sequence[OCRLine], idxs: Sequence[int]
) -> tuple[float, float, float, float]:
    xs0 = [float(lines[i].bbox[0]) for i in idxs]
    ys0 = [float(lines[i].bbox[1]) for i in idxs]
    xs1 = [float(lines[i].bbox[2]) for i in idxs]
    ys1 = [float(lines[i].bbox[3]) for i in idxs]
    return (min(xs0), min(ys0), max(xs1), max(ys1))


def _reading_order_indices(lines: Sequence[OCRLine], idxs: Sequence[int]) -> list[int]:
    if len(idxs) <= 1:
        return list(idxs)
    ordered = sorted(idxs, key=lambda i: float(lines[i].bbox[1]))
    rows: list[list[Any]] = []  # [y0, y1, [idx...]]
    for k in ordered:
        b = lines[k].bbox
        placed = False
        for row in rows:
            ov = min(row[1], b[3]) - max(row[0], b[1])
            if ov > 0.5 * min(row[1] - row[0], b[3] - b[1]):
                row[2].append(k)
                row[0] = min(row[0], b[1])
                row[1] = max(row[1], b[3])
                placed = True
                break
        if not placed:
            rows.append([float(b[1]), float(b[3]), [k]])
    rows.sort(key=lambda r: r[0])
    out: list[int] = []
    for _, _, ks in rows:
        ks.sort(key=lambda i: float(lines[i].bbox[0]))
        out.extend(ks)
    return out


def decode_tables(
    lines: Sequence[OCRLine],
    node_logits: np.ndarray,
    pair_logits: np.ndarray,
    *,
    table_thresh: float = 0.0,
) -> list[OCRTable]:
    """Decode LayoutNet logits into structured :class:`OCRTable` objects."""
    n = len(lines)
    if n < 2:
        return []
    on = [i for i in range(n) if float(node_logits[i, 0]) > table_thresh]
    if len(on) < 2:
        return []
    same_table = pair_logits[0][np.ix_(on, on)]
    groups = [
        [on[idx] for idx in grp] for grp in _avg_link(same_table, 0.0) if len(grp) >= 2
    ]
    if not groups:
        return []

    hm = float(median([max(1.0, ln.height) for ln in lines]))

    # Merge stacked table fragments aligned horizontally within 3 lines
    while len(groups) > 1:
        ext = [_bbox_of(lines, g) for g in groups]
        merged_pair: tuple[int, int] | None = None
        for a in range(len(groups)):
            for b in range(len(groups)):
                if a == b:
                    continue
                aa, bb = ext[a], ext[b]
                gap = bb[1] - aa[3]
                ov = min(aa[2], bb[2]) - max(aa[0], bb[0])
                if 0.0 <= gap < 3.0 * 1.4 * hm and ov > 0.7 * min(
                    aa[2] - aa[0], bb[2] - bb[0]
                ):
                    merged_pair = (a, b)
                    break
            if merged_pair is not None:
                break
        if merged_pair is None:
            break
        a, b = merged_pair
        groups[a] = sorted(groups[a] + groups[b])
        groups.pop(b)

    # Absorb stray units lying inside a table bbox
    taken = [False] * n
    for grp in groups:
        for i in grp:
            taken[i] = True
    for grp in groups:
        bx0, by0, bx1, by1 = _bbox_of(lines, grp)
        for i in range(n):
            if taken[i] or float(node_logits[i, 0]) < -8.0:
                continue
            b = lines[i].bbox
            cx, cy = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])
            if bx0 <= cx <= bx1 and by0 <= cy <= by1:
                grp.append(i)
                taken[i] = True
        grp.sort()

    # Grow table over immediate header band when supported by header logits
    for grp in groups:
        for _ in range(3):
            bx0, by0, bx1, _ = _bbox_of(lines, grp)
            above = [
                i
                for i in range(n)
                if not taken[i]
                and float(node_logits[i, 0]) > -8.0
                and lines[i].bbox[3] <= by0 + 0.2 * hm
                and by0 - lines[i].bbox[3] < 4.0 * 1.4 * hm
            ]
            if not above:
                break
            low = max(above, key=lambda i: float(lines[i].bbox[3]))
            ly0, ly1 = lines[low].bbox[1], lines[low].bbox[3]
            band = [
                i
                for i in above
                if min(ly1, lines[i].bbox[3]) - max(ly0, lines[i].bbox[1])
                > 0.3 * min(ly1 - ly0, lines[i].height)
                and lines[i].bbox[2] >= bx0 - hm
                and lines[i].bbox[0] <= bx1 + hm
            ]
            if not band:
                break
            if any(_CAPTION_RE.match(lines[i].text) for i in band):
                break
            hdr_hits = sum(1 for i in band if float(node_logits[i, 1]) > 0.0)
            if hdr_hits * 2 >= len(band):
                for i in band:
                    grp.append(i)
                    taken[i] = True
                grp.sort()
            else:
                break

    tables: list[OCRTable] = []
    for grp in groups:
        tbl = _decode_single_grid(lines, grp, node_logits, pair_logits)
        if tbl is not None:
            tables.append(tbl)
    tables.sort(key=lambda t: (t.bbox[1], t.bbox[0]))
    return tables


def _decode_single_grid(
    lines: Sequence[OCRLine],
    idxs: Sequence[int],
    node_logits: np.ndarray,
    pair_logits: np.ndarray,
) -> OCRTable | None:
    m = len(idxs)
    if m == 0:
        return None
    bxs = np.array([lines[i].bbox for i in idxs], dtype=np.float64)
    hh = np.maximum(1e-3, bxs[:, 3] - bxs[:, 1])

    cell_p = np.zeros((m, m), dtype=np.float64)
    for a in range(m):
        ia = idxs[a]
        for b in range(m):
            ib = idxs[b]
            vgap = max(bxs[b, 1] - bxs[a, 3], bxs[a, 1] - bxs[b, 3])
            xov = min(bxs[a, 2], bxs[b, 2]) - max(bxs[a, 0], bxs[b, 0])
            lim = 0.8 * min(hh[a], hh[b])
            stacked = vgap < lim and vgap > -0.5 * min(hh[a], hh[b]) and xov > 0.0
            forced = (
                min(float(pair_logits[1, ia, ib]), float(pair_logits[2, ia, ib])) - 1.5
                if stacked
                else -math.inf
            )
            cell_p[a, b] = max(float(pair_logits[3, ia, ib]), forced)

    cells_idx = _avg_link(cell_p, 0.0)
    nc = len(cells_idx)
    if nc == 0:
        return None
    cb = [_bbox_of(lines, [idxs[i] for i in grp]) for grp in cells_idx]

    def _cell_logits(k: int, lo_axis: int, hi_axis: int) -> np.ndarray:
        out = np.zeros((nc, nc), dtype=np.float64)
        for a in range(nc):
            for b in range(a + 1, nc):
                vals = [
                    float(pair_logits[k, idxs[i], idxs[j]])
                    for i in cells_idx[a]
                    for j in cells_idx[b]
                ]
                v = float(np.mean(vals))
                if (
                    min(cb[a][hi_axis], cb[b][hi_axis])
                    - max(cb[a][lo_axis], cb[b][lo_axis])
                    <= 0.0
                ):
                    v -= 3.0
                out[a, b] = v
                out[b, a] = v
        return out

    if nc > 1:
        rows = _span_link(_cell_logits(1, 1, 3))
        cols = _span_link(_cell_logits(2, 0, 2))
    else:
        rows = [[0]]
        cols = [[0]]

    rows.sort(key=lambda g: float(np.mean([0.5 * (cb[c][1] + cb[c][3]) for c in g])))
    cols.sort(key=lambda g: float(np.mean([0.5 * (cb[c][0] + cb[c][2]) for c in g])))

    r_in: list[list[int]] = [[] for _ in range(nc)]
    c_in: list[list[int]] = [[] for _ in range(nc)]
    for rk, grp in enumerate(rows):
        for c in grp:
            r_in[c].append(rk)
    for ck, grp in enumerate(cols):
        for c in grp:
            c_in[c].append(ck)

    n_rows = len(rows)
    n_cols = len(cols)
    head_rows_list: list[int] = []
    for rk, grp in enumerate(rows):
        unit_ids = [idxs[i] for c in grp for i in cells_idx[c]]
        if unit_ids:
            pos = sum(1 for uid in unit_ids if float(node_logits[uid, 1]) > 0.0)
            if pos / len(unit_ids) > 0.5:
                head_rows_list.append(rk)
    head_set = set(head_rows_list)

    owner = [[-1 for _ in range(n_cols)] for _ in range(n_rows)]
    placed_mut: list[dict[str, Any]] = []
    order = sorted(range(nc), key=lambda c: (min(r_in[c]), min(c_in[c])))
    for c in order:
        r0, r1 = min(r_in[c]), max(r_in[c])
        c0, c1 = min(c_in[c]), max(c_in[c])
        ordered_units = _reading_order_indices(lines, [idxs[i] for i in cells_idx[c]])
        text = " ".join(
            lines[u].text.strip() for u in ordered_units if lines[u].text.strip()
        )
        span_slots = [(r, q) for r in range(r0, r1 + 1) for q in range(c0, c1 + 1)]
        if any(owner[r][q] != -1 for r, q in span_slots):
            free = next(((r, q) for r, q in span_slots if owner[r][q] == -1), None)
            if free is None:
                o_idx = owner[r0][c0]
                if o_idx >= 0:
                    placed_mut[o_idx]["text"] = (
                        f"{placed_mut[o_idx]['text']} {text}".strip()
                    )
                continue
            r0 = r1 = free[0]
            c0 = c1 = free[1]
        pi = len(placed_mut)
        placed_mut.append(
            {
                "row": r0,
                "col": c0,
                "rowspan": r1 - r0 + 1,
                "colspan": c1 - c0 + 1,
                "text": text,
                "bbox": cb[c],
                "is_header": r0 in head_set,
            }
        )
        for r in range(r0, r1 + 1):
            for q in range(c0, c1 + 1):
                owner[r][q] = pi

    cells_out = tuple(OCRTableCell(**item) for item in placed_mut)
    return OCRTable(
        n_rows=n_rows,
        n_cols=n_cols,
        cells=cells_out,
        header_rows=tuple(head_rows_list),
        bbox=_bbox_of(lines, idxs),
    )


def _merge_x_intervals(
    intervals: Sequence[tuple[float, float, int]],
    min_gap: float,
) -> list[list[int]]:
    """Group item indices into disjoint vertical columns separated by >= ``min_gap``."""
    if not intervals:
        return []
    ordered = sorted(intervals, key=lambda item: (item[0], item[1]))
    clusters: list[tuple[float, float, list[int]]] = []
    for x0, x1, idx in ordered:
        if not clusters or (x0 - clusters[-1][1]) >= min_gap:
            clusters.append((x0, x1, [idx]))
        else:
            prev_x0, prev_x1, members = clusters[-1]
            members.append(idx)
            clusters[-1] = (prev_x0, max(prev_x1, x1), members)
    return [members for _, _, members in clusters]


def _xy_cut_order_indices(
    bboxes: Sequence[tuple[float, float, float, float]],
    indices: Sequence[int],
    *,
    depth: int = 0,
    max_depth: int = 8,
) -> list[int]:
    """Order 2D bounding boxes in natural multi-column reading order via XY-Cut.

    Handles 1-column, 2-column, 3-column, and mixed spanning-header/figure +
    multi-column layouts cleanly without interleaving across columns.
    """
    idxs = list(indices)
    if len(idxs) <= 1 or depth >= max_depth:
        idxs.sort(key=lambda i: (bboxes[i][1], bboxes[i][0]))
        return idxs

    rx0 = min(bboxes[i][0] for i in idxs)
    rx1 = max(bboxes[i][2] for i in idxs)
    rw = max(1e-6, rx1 - rx0)

    # 1) Identify wide spanning blocks (e.g. Title, Abstract, full-width Figure/Table)
    #    only when narrower column-like blocks also coexist in this region.
    spanning_thresh = rw * 0.62
    wide_idxs = [i for i in idxs if (bboxes[i][2] - bboxes[i][0]) >= spanning_thresh]
    narrow_idxs = [i for i in idxs if (bboxes[i][2] - bboxes[i][0]) < spanning_thresh]

    if wide_idxs and len(narrow_idxs) >= 2:
        # Sort spanning elements top-to-bottom and partition narrow elements into
        # horizontal bands strictly above / between / below them.
        wide_sorted = sorted(wide_idxs, key=lambda i: (bboxes[i][1], bboxes[i][0]))
        bands: list[tuple[str, list[int]]] = []
        remaining = list(narrow_idxs)
        for w_idx in wide_sorted:
            wy0, wy1 = bboxes[w_idx][1], bboxes[w_idx][3]
            wh = max(1e-6, wy1 - wy0)
            above: list[int] = []
            later: list[int] = []
            for n_idx in remaining:
                ny_mid = 0.5 * (bboxes[n_idx][1] + bboxes[n_idx][3])
                if ny_mid < wy0 + 0.25 * wh:
                    above.append(n_idx)
                else:
                    later.append(n_idx)
            if above:
                bands.append(("region", above))
            bands.append(("wide", [w_idx]))
            remaining = later
        if remaining:
            bands.append(("region", remaining))

        # Only accept the horizontal band split if it actually made progress.
        if len(bands) > 1:
            ordered_out: list[int] = []
            for kind, members in bands:
                if kind == "wide" or len(members) <= 1:
                    ordered_out.extend(members)
                else:
                    ordered_out.extend(
                        _xy_cut_order_indices(
                            bboxes, members, depth=depth + 1, max_depth=max_depth
                        )
                    )
            return ordered_out

    # 2) Detect clean vertical column gutters (supports 2, 3, or N columns).
    min_gutter = max(0.014 * rw, 6.0 if rw > 20.0 else 0.012)
    inset_cap = 0.008 * rw
    x_intervals: list[tuple[float, float, int]] = []
    for i in idxs:
        bx0, _, bx1, _ = bboxes[i]
        bw = max(0.0, bx1 - bx0)
        inset = min(bw * 0.04, inset_cap)
        x_intervals.append((bx0 + inset, max(bx0 + inset, bx1 - inset), i))

    col_clusters = _merge_x_intervals(x_intervals, min_gutter)
    if len(col_clusters) >= 2:
        # Verify columns actually overlap vertically (not just indented single-column lines).
        col_y_spans = [
            (
                min(bboxes[i][1] for i in grp),
                max(bboxes[i][3] for i in grp),
            )
            for grp in col_clusters
        ]
        has_vertical_overlap = False
        for a in range(len(col_y_spans)):
            for b in range(a + 1, len(col_y_spans)):
                ov = min(col_y_spans[a][1], col_y_spans[b][1]) - max(
                    col_y_spans[a][0], col_y_spans[b][0]
                )
                if ov > 0.0:
                    has_vertical_overlap = True
                    break
            if has_vertical_overlap:
                break
        if has_vertical_overlap:
            ordered_cols: list[int] = []
            for grp in col_clusters:
                ordered_cols.extend(
                    _xy_cut_order_indices(
                        bboxes, grp, depth=depth + 1, max_depth=max_depth
                    )
                )
            return ordered_cols

    # 3) Fallback: clean top-to-bottom, left-to-right within the column/region.
    idxs.sort(key=lambda i: (bboxes[i][1], bboxes[i][0]))
    return idxs


def order_layout_blocks_for_reading(
    blocks: Sequence[OCRLayoutBlock],
) -> list[OCRLayoutBlock]:
    """Sort ``OCRLayoutBlock`` items in multi-column academic reading order.

    Places ``PageHeader`` first, orders body/title/table/caption blocks via
    recursive XY-Cut (preserving 2-column, 3-column, and spanning bands),
    defers ``Footnote`` blocks cleanly after body columns, and places
    ``PageFooter`` last.
    """
    items = list(blocks)
    if len(items) <= 1:
        return items

    headers: list[OCRLayoutBlock] = []
    footers: list[OCRLayoutBlock] = []
    footnotes: list[OCRLayoutBlock] = []
    body: list[OCRLayoutBlock] = []
    for blk in items:
        cls = str(blk.layout_class or "").strip().lower()
        if cls == "pageheader":
            headers.append(blk)
        elif cls == "pagefooter":
            footers.append(blk)
        elif cls == "footnote":
            footnotes.append(blk)
        else:
            body.append(blk)

    headers.sort(key=lambda b: (b.bbox[1], b.bbox[0]))
    footers.sort(key=lambda b: (b.bbox[1], b.bbox[0]))

    ordered_body = body
    if len(body) > 1:
        body_boxes = [b.bbox for b in body]
        order = _xy_cut_order_indices(body_boxes, list(range(len(body))))
        ordered_body = [body[i] for i in order]

    ordered_footnotes = footnotes
    if len(footnotes) > 1:
        fn_boxes = [b.bbox for b in footnotes]
        fn_order = _xy_cut_order_indices(fn_boxes, list(range(len(footnotes))))
        ordered_footnotes = [footnotes[i] for i in fn_order]

    return [*headers, *ordered_body, *ordered_footnotes, *footers]


def decode_layout_blocks(
    lines: Sequence[OCRLine],
    cls_logits: np.ndarray,
    pair_logits: np.ndarray,
) -> tuple[list[str], list[OCRLayoutBlock]]:
    """Decode per-line semantic class labels and grouped layout blocks."""
    n = len(lines)
    if n == 0:
        return [], []
    # Softmax over class head [N, C]
    shifted = cls_logits - np.max(cls_logits, axis=-1, keepdims=True)
    probs = np.exp(shifted)
    probs = probs / np.maximum(1e-9, np.sum(probs, axis=-1, keepdims=True))
    n_cls = int(probs.shape[-1])

    def _cls_name(idx: int) -> str:
        return (
            OCRIA_LAYOUT_CLASSES[idx]
            if 0 <= idx < len(OCRIA_LAYOUT_CLASSES)
            else "Text"
        )

    line_classes = [_cls_name(int(np.argmax(probs[i]))) for i in range(n)]

    if pair_logits.shape[0] >= 5:
        groups = _avg_link(pair_logits[4], 0.0)
    else:
        groups = [[i] for i in range(n)]

    blocks: list[OCRLayoutBlock] = []
    for grp in groups:
        ordered = _reading_order_indices(lines, grp)
        weights = np.array(
            [max(1, len(lines[i].text.strip())) for i in ordered], dtype=np.float64
        )
        weighted_probs = (probs[ordered].astype(np.float64) * weights[:, None]).sum(
            axis=0
        )
        best_cls = _cls_name(
            int(np.argmax(weighted_probs[: min(n_cls, len(OCRIA_LAYOUT_CLASSES))]))
        )
        text = "\n".join(
            lines[i].text.strip() for i in ordered if lines[i].text.strip()
        )
        blocks.append(
            OCRLayoutBlock(
                layout_class=best_cls,
                bbox=_bbox_of(lines, ordered),
                text=text,
                line_indices=tuple(ordered),
            )
        )
    blocks = order_layout_blocks_for_reading(blocks)
    return line_classes, blocks


# ---------------------------------------------------------------------------
# High-level LayoutNet ONNX Runner
# ---------------------------------------------------------------------------


class OcriaLayoutNetOnnx:
    """Native ONNX Runtime runner for OCRia-nano-1 LayoutNet (``tablenet.onnx``)."""

    def __init__(self, session: Any) -> None:
        self.session = session
        self._expected_feat_dim = FEAT_DIM_FULL
        for inp in self.session.get_inputs():
            if (
                inp.name == "feats"
                and len(inp.shape) >= 3
                and isinstance(inp.shape[2], int)
            ):
                self._expected_feat_dim = int(inp.shape[2])
                break

    @classmethod
    def from_model_path(
        cls, model_path: str | Path, *, threads: int = 0
    ) -> OcriaLayoutNetOnnx:
        path = Path(model_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(
                f"OCRia-nano-1 LayoutNet file not found: {path}. "
                "Download it with `annolid-run ocr download --with-layout`."
            )
        return cls(_create_layout_session(path, threads=threads))

    def analyze(
        self,
        image_rgb: np.ndarray,
        lines: Sequence[OCRLine],
        *,
        dpi: float = 150.0,
    ) -> tuple[list[OCRLine], tuple[OCRTable, ...], tuple[OCRLayoutBlock, ...]]:
        """Run LayoutNet on recognized lines + page image.

        Returns ``(annotated_lines, tables, layout_blocks)``.
        """
        n = len(lines)
        if n == 0 or n > MAX_LAYOUT_UNITS:
            return list(lines), (), ()

        ih, iw = image_rgb.shape[:2]
        gray = (
            cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
            if image_rgb.ndim == 3
            else image_rgb
        )
        # Coordinates are in image pixels; scale max stroke thickness with DPI.
        max_rule_px = max(2.5, 2.5 * max(72.0, float(dpi)) / 72.0)
        h_rules, v_rules = detect_ruling_lines(
            gray, scale_px_per_unit=1.0, max_thickness_px=max_rule_px
        )

        feats_full, pairf = _build_unit_and_pair_features(
            lines, float(iw), float(ih), h_rules, v_rules
        )
        fd = min(self._expected_feat_dim, feats_full.shape[1])
        feats = np.ascontiguousarray(feats_full[:, :fd][None, :, :], dtype=np.float32)
        mask = np.ones((1, n), dtype=bool)
        pairf_b = np.ascontiguousarray(pairf[None, :, :, :], dtype=np.float32)
        canvas, boxes, valid = _build_image_inputs(image_rgb, lines)

        node_out, pair_out, cls_out = self.session.run(
            ["node", "pair", "cls"],
            {
                "feats": feats,
                "mask": mask,
                "pairf": pairf_b,
                "image": canvas,
                "boxes": boxes,
                "valid": valid,
            },
        )
        node_arr = np.asarray(node_out, dtype=np.float32)[0]  # [N, 2]
        pair_arr = np.asarray(pair_out, dtype=np.float32)[0]  # [P, N, N]
        cls_arr = np.asarray(cls_out, dtype=np.float32)[0]  # [N, C]

        tables = tuple(decode_tables(lines, node_arr, pair_arr))
        line_classes, blocks = decode_layout_blocks(lines, cls_arr, pair_arr)

        annotated = [
            OCRLine(
                text=ln.text,
                bbox=ln.bbox,
                confidence=ln.confidence,
                polygon=ln.polygon,
                words=ln.words,
                script=ln.script,
                faint=ln.faint,
                layout_class=lc,
            )
            for ln, lc in zip(lines, line_classes)
        ]
        return annotated, tables, tuple(blocks)


__all__ = [
    "IMG_SIDE",
    "LAYOUT_MODEL_FILE",
    "MAX_LAYOUT_UNITS",
    "OcriaLayoutNetOnnx",
    "decode_layout_blocks",
    "decode_tables",
    "detect_ruling_lines",
    "order_layout_blocks_for_reading",
]
