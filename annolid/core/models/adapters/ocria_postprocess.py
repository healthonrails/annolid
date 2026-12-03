"""Post-processing helpers for OCRia-nano-1: DB unclipping, merging, reading order, word projection, and text cleanup.

Pure OpenCV + NumPy helpers with zero optional ML dependencies so lean
``annolid[gui]`` installs import this module cleanly.
"""

from __future__ import annotations

from collections import Counter
import logging
import math
from typing import Any, Sequence

import cv2
import numpy as np

from annolid.core.models.adapters.ocria_preprocess import (
    _crop_quad_rotated_tall,
    _inside_quad_extent,
    _quad_center,
    _quad_extent,
    _quad_height,
    _reading_frame,
    order_quad,
)
from annolid.domain.ocr import OCRIA_SCRIPT_GROUPS, OCRLine, OCRWord

logger = logging.getLogger(__name__)

# Post-processing constants matching upstream benchmarked defaults.
_SHRINK = 0.3
_DET_DEFAULT_THRESH = 0.5
_DET_DEFAULT_MERGE = 0.6
_DET_MIN_SCORE = 0.6
_ADAPTIVE_MIN_H = 14.0
_ADAPTIVE_TARGET_H = 22.0
_ADAPTIVE_MAX_SIDE = 3200
_ADAPTIVE_QUANTILE = 0.25
_ADAPTIVE_MIN_COVER = 0.003
_ADAPTIVE_MIN_GAIN = 1.15
_ADAPTIVE_MIN_TEXT_H = 6.0
_DISPLAY_RATIO = 3.0
_FAINT_THRESH = 0.1
_FAINT_MAX = 24
_FAINT_CONF = 0.9
_TILE_MIN_BOXES = 400
_TILE_MAX_MEDIAN_H = 15.0
_TILE_MIN_TEXT_COVER = 0.15
_TILE_LARGE_LINE = 2.5
_LARGE_PIECE_H = 0.4

# Homoglyph cleanup tables matching run-llama/liteparse page.rs.
_HOMO_FROM = "аеорсухкіјѕԁԛԝАВЕКМНОРСТХІЈЅΑΒΕΖΗΙΚΜΝΟΡΤΥΧοαν"
_HOMO_TO = "aeopcyxkijsdqwABEKMHOPCTXIJSABEZHIKMNOPTYXoav"
_HOMO_EXTRA_FROM = "ՍսՕօոհցզաԼՏนทรอบ๐ບນຣ໐၀ဝ"
_HOMO_EXTRA_TO = "UuOonhgqwLSunsououusooo"
_HOMO_MAP: dict[str, str] = dict(
    zip(_HOMO_FROM + _HOMO_EXTRA_FROM, _HOMO_TO + _HOMO_EXTRA_TO)
)
_CYR_FROM = "aceopxyiABCEHKMOPTXYIΑΒΓΕΗΚΜΟΠΡΤΧαο"
_CYR_TO = "асеорхуіАВСЕНКМОРТХУІАВГЕНКМОПРТХао"
_CYR_MAP: dict[str, str] = dict(zip(_CYR_FROM, _CYR_TO))
_DIGIT_ZEROS: tuple[int, ...] = (
    0x0660,
    0x06F0,
    0x0966,
    0x09E6,
    0x0A66,
    0x0AE6,
    0x0B66,
    0x0BE6,
    0x0C66,
    0x0CE6,
    0x0D66,
    0x0DE6,
    0x0E50,
    0x0ED0,
    0x0F20,
    0x1040,
    0x1090,
    0x17E0,
)
_RTL_BRACKET_MIRROR: dict[str, str] = {
    "(": ")",
    ")": "(",
    "[": "]",
    "]": "[",
    "{": "}",
    "}": "{",
    "<": ">",
    ">": "<",
    "«": "»",
    "»": "«",
}


def _sort_reading_quads(boxes: list[np.ndarray]) -> list[np.ndarray]:
    return sorted(
        boxes,
        key=lambda q: (round(float(q[:, 1].min()) / 8.0), float(q[:, 0].min())),
    )


def merge_collinear(boxes: Sequence[np.ndarray], gap: float = 0.6) -> list[np.ndarray]:
    """Join near-horizontal collinear line quads separated by at most ``gap`` line heights."""
    n = len(boxes)
    if n < 2:
        return [np.asarray(b, dtype=np.float32) for b in boxes]
    max_tilt = 0.35
    max_perp = 0.35
    min_h_ratio = 0.6
    max_dangle = 0.07
    cos_min = 1.0 - max_dangle * max_dangle / 2.0

    centers = [b.mean(axis=0) for b in boxes]
    us: list[np.ndarray] = []
    vs: list[np.ndarray] = []
    lengths: list[float] = []
    heights: list[float] = []
    flat: list[bool] = []
    for q in boxes:
        d = q[1] - q[0]
        l_val = max(1e-3, float(np.hypot(d[0], d[1])))
        u = d / l_val
        h_val = max(1e-3, float(np.hypot(q[3, 0] - q[0, 0], q[3, 1] - q[0, 1])))
        us.append(u)
        vs.append(np.array([-u[1], u[0]], dtype=np.float32))
        lengths.append(l_val)
        heights.append(h_val)
        flat.append(abs(float(u[1])) <= max_tilt and l_val >= 0.5 * h_val)

    right = [-1] * n
    left_best_g = [math.inf] * n
    left_best_a = [-1] * n

    for a in range(n):
        if not flat[a]:
            continue
        best_g = math.inf
        best_b = -1
        ua = us[a]
        va = vs[a]
        ca = centers[a]
        la = lengths[a]
        ha = heights[a]
        for b in range(n):
            if a == b or not flat[b]:
                continue
            dx = float(centers[b][0] - ca[0])
            dy = float(centers[b][1] - ca[1])
            along = dx * float(ua[0]) + dy * float(ua[1])
            if along <= 0.0:
                continue
            hb = heights[b]
            if min(ha, hb) / max(ha, hb) < min_h_ratio:
                continue
            if abs(float(ua[0] * us[b][0] + ua[1] * us[b][1])) < cos_min:
                continue
            hm = 0.5 * (ha + hb)
            perp = abs(dx * float(va[0]) + dy * float(va[1]))
            if perp > max_perp * hm:
                continue
            g = along - 0.5 * (la + lengths[b])
            if g <= gap * hm and g >= -0.5 * min(la, lengths[b]):
                if g < best_g:
                    best_g = g
                    best_b = b
                if g < left_best_g[b]:
                    left_best_g[b] = g
                    left_best_a[b] = a
        right[a] = best_b

    nxt = [-1] * n
    has_prev = [False] * n
    for a in range(n):
        b = right[a]
        if b >= 0 and left_best_a[b] == a:
            nxt[a] = b
            has_prev[b] = True

    out: list[np.ndarray] = []
    seen = [False] * n
    for a in range(n):
        if has_prev[a] or seen[a]:
            continue
        chain = [a]
        seen[a] = True
        while True:
            nx = nxt[chain[-1]]
            if nx < 0 or seen[nx]:
                break
            chain.append(nx)
            seen[nx] = True
        if len(chain) == 1:
            out.append(boxes[a])
            continue
        pts = np.vstack([boxes[i] for i in chain])
        k = max(chain, key=lambda idx: lengths[idx])
        ca = pts.mean(axis=0)
        ua = us[k]
        va = vs[k]
        rel = pts - ca
        pa = rel @ ua
        pb = rel @ va
        a0, a1 = float(pa.min()), float(pa.max())
        b0, b1 = float(pb.min()), float(pb.max())
        merged = np.array(
            [
                ca + ua * a0 + va * b0,
                ca + ua * a1 + va * b0,
                ca + ua * a1 + va * b1,
                ca + ua * a0 + va * b1,
            ],
            dtype=np.float32,
        )
        out.append(order_quad(merged))

    for i in range(n):
        if not seen[i]:
            out.append(boxes[i])
    return out


def _merge_scales(
    coarse: Sequence[np.ndarray],
    fine: Sequence[np.ndarray],
    display_h: float,
) -> list[np.ndarray]:
    same_line_h = 0.6
    missed = 0.2
    blob = 0.4
    whole = 0.8
    drop_fine = [False] * len(fine)
    fine_ext = [_quad_extent(f) for f in fine]
    fine_ctr = [_quad_center(f) for f in fine]
    fine_h = [_quad_height(f) for f in fine]
    kept: list[np.ndarray] = []

    for b in coarse:
        bh = _quad_height(b)
        if bh < display_h:
            continue
        bx0, by0, bx1, by1 = _quad_extent(b)
        area = max(1.0, (bx1 - bx0) * (by1 - by0))
        covered = 0.0
        for fx0, fy0, fx1, fy1 in fine_ext:
            ix = max(0.0, min(fx1, bx1) - max(fx0, bx0))
            iy = max(0.0, min(fy1, by1) - max(fy0, by0))
            covered += ix * iy
        if covered < missed * area:
            kept.append(b)
            continue
        within = [
            i
            for i in range(len(fine))
            if not drop_fine[i] and _inside_quad_extent(b, fine_ctr[i])
        ]
        pieces = [i for i in within if fine_h[i] >= same_line_h * bh]
        lower = [i for i in within if fine_h[i] < same_line_h * bh]
        lower_area = sum(
            (fine_ext[i][2] - fine_ext[i][0]) * (fine_ext[i][3] - fine_ext[i][1])
            for i in lower
        )
        if not pieces or lower_area >= blob * area:
            continue
        span = max(fine_ext[i][2] - fine_ext[i][0] for i in pieces)
        if len(pieces) >= 2 or span < whole * (bx1 - bx0):
            kept.append(b)
            for i in pieces:
                drop_fine[i] = True

    kept.extend(f for f, d in zip(fine, drop_fine) if not d)
    return kept


def extract_detector_boxes(
    prob_2d: np.ndarray,
    *,
    thresh: float,
    min_score: float,
    merge: float,
    stride: float,
    sx: float,
    sy: float,
    img_w: int,
    img_h: int,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Extract unclipped, collinear-merged, reading-ordered quads from DB probability map."""
    mask = prob_2d > thresh
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=4
    )
    boxes: list[np.ndarray] = []
    for lbl in range(1, int(num_labels)):
        if int(stats[lbl, cv2.CC_STAT_AREA]) < 2:
            continue
        cx0 = int(stats[lbl, cv2.CC_STAT_LEFT])
        cy0 = int(stats[lbl, cv2.CC_STAT_TOP])
        cw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        ch = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        sub_mask = labels[cy0 : cy0 + ch, cx0 : cx0 + cw] == lbl
        sub_prob = prob_2d[cy0 : cy0 + ch, cx0 : cx0 + cw]
        if float(sub_prob[sub_mask].mean()) < min_score:
            continue
        pts_list: list[tuple[float, float]] = []
        for row_i in range(ch):
            xs = np.nonzero(sub_mask[row_i])[0]
            if xs.size == 0:
                continue
            lx = float(cx0 + int(xs[0]))
            rx = float(cx0 + int(xs[-1])) + 1.0
            ry = float(cy0 + row_i)
            pts_list.extend(
                (
                    (lx * stride, ry * stride),
                    (lx * stride, (ry + 1.0) * stride),
                    (rx * stride, ry * stride),
                    (rx * stride, (ry + 1.0) * stride),
                )
            )
        if not pts_list:
            continue
        pts_np = np.asarray(pts_list, dtype=np.float32)
        (rcx, rcy), (rw, rh), angle = cv2.minAreaRect(pts_np)
        w_is_horizontal = abs(((float(angle) + 90.0) % 180.0) - 90.0) < 45.0
        kernel_h = float(rh) if w_is_horizontal else float(rw)
        line_h = kernel_h / (1.0 - 2.0 * _SHRINK)
        expand = 2.0 * _SHRINK * line_h
        quad = cv2.boxPoints(
            (
                (float(rcx), float(rcy)),
                (float(rw) + expand, float(rh) + expand),
                float(angle),
            )
        )
        quad[:, 0] = np.clip(quad[:, 0] / sx, 0.0, float(img_w))
        quad[:, 1] = np.clip(quad[:, 1] / sy, 0.0, float(img_h))
        boxes.append(order_quad(quad))

    if merge > 0.0:
        boxes = merge_collinear(boxes, merge)
    boxes = _sort_reading_quads(boxes)
    return boxes, mask


def extract_faint_boxes(
    prob_2d: np.ndarray,
    mask: np.ndarray,
    stride: float,
    sx: float,
    sy: float,
    boxes: Sequence[np.ndarray],
    img_w: int,
    img_h: int,
) -> list[np.ndarray]:
    """Recover faint short-token quads aligned with horizontal detected text rows."""
    pad = 0.35
    lines = [_quad_extent(q) for q in boxes]
    rows = [
        ext
        for q, ext in zip(boxes, lines)
        if abs(float(q[1, 1] - q[0, 1])) <= 0.1 * (ext[2] - ext[0])
    ]
    if not rows:
        return []
    weak = (prob_2d > _FAINT_THRESH).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        weak, connectivity=4
    )
    cands: list[tuple[float, np.ndarray]] = []
    for lbl in range(1, int(num_labels)):
        cx0 = int(stats[lbl, cv2.CC_STAT_LEFT])
        cy0 = int(stats[lbl, cv2.CC_STAT_TOP])
        cw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        ch = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        sub_c = labels[cy0 : cy0 + ch, cx0 : cx0 + cw] == lbl
        if bool(np.any(mask[cy0 : cy0 + ch, cx0 : cx0 + cw][sub_c])):
            continue
        x0 = float(cx0) * stride / sx
        y0 = float(cy0) * stride / sy
        x1 = float(cx0 + cw) * stride / sx
        y1 = float(cy0 + ch) * stride / sy
        cy = 0.5 * (y0 + y1)
        matching_rows = [
            r
            for r in rows
            if r[1] + 0.25 * (r[3] - r[1]) <= cy <= r[3] - 0.25 * (r[3] - r[1])
        ]
        if not matching_rows:
            continue
        best_row = min(matching_rows, key=lambda r: abs(r[1] + r[3] - 2.0 * cy))
        rh = best_row[3] - best_row[1]
        if (y1 - y0) > 0.8 * rh or (x1 - x0) > 1.5 * rh:
            continue
        bx0 = max(0.0, x0 - pad * rh)
        bx1 = min(float(img_w), x1 + pad * rh)
        by0 = max(0.0, best_row[1])
        by1 = min(float(img_h), best_row[3])
        area = max(1e-6, (bx1 - bx0) * (by1 - by0))
        covered = any(
            max(0.0, min(bx1, l_ext[2]) - max(bx0, l_ext[0]))
            * max(0.0, min(by1, l_ext[3]) - max(by0, l_ext[1]))
            > 0.2 * area
            for l_ext in lines
        )
        if covered:
            continue
        peak = float(prob_2d[cy0 : cy0 + ch, cx0 : cx0 + cw][sub_c].max())
        quad = np.array(
            [[bx0, by0], [bx1, by0], [bx1, by1], [bx0, by1]], dtype=np.float32
        )
        cands.append((peak, quad))
    cands.sort(key=lambda item: item[0], reverse=True)
    return [q for _, q in cands[:_FAINT_MAX]]


def compute_adaptive_side(
    boxes: Sequence[np.ndarray],
    scale: float,
    img_shape: tuple[int, ...],
    *,
    long_side: int,
) -> tuple[int, float] | None:
    """Compute second-pass detector long side for small-print pages, if warranted."""
    if len(boxes) < 8:
        return None
    hs: list[tuple[float, float]] = []
    for q in boxes:
        hq = _quad_height(q) * scale
        if hq >= _ADAPTIVE_MIN_TEXT_H:
            length = float(np.hypot(q[1, 0] - q[0, 0], q[1, 1] - q[0, 1]))
            hs.append((hq, length))
    if not hs:
        return None
    hs.sort(key=lambda item: item[0])
    total_len = sum(item[1] for item in hs)
    acc = 0.0
    h_q = hs[-1][0]
    for hk, length in hs:
        acc += length
        if acc >= _ADAPTIVE_QUANTILE * total_len:
            h_q = hk
            break
    if h_q >= _ADAPTIVE_MIN_H:
        return None
    page_area = float(max(1, img_shape[0] * img_shape[1]))
    cover = (
        sum(
            (ext[2] - ext[0]) * (ext[3] - ext[1])
            for q in boxes
            if _ADAPTIVE_MIN_TEXT_H <= _quad_height(q) * scale < _ADAPTIVE_MIN_H
            for ext in (_quad_extent(q),)
        )
        / page_area
    )
    if cover < _ADAPTIVE_MIN_COVER:
        return None
    side = min(int(long_side * _ADAPTIVE_TARGET_H / h_q), _ADAPTIVE_MAX_SIDE)
    side = (side // 32) * 32
    side = min(side, max(img_shape[0], img_shape[1]))
    if float(side) < float(long_side) * _ADAPTIVE_MIN_GAIN:
        return None
    return side, h_q / max(scale, 1e-6)


def is_dense_large_page(
    boxes: Sequence[np.ndarray],
    scale: float,
    img_shape: tuple[int, ...],
) -> bool:
    """Return True when a high-resolution page is dense enough to warrant tiled OCR."""
    if max(img_shape[0], img_shape[1]) <= _ADAPTIVE_MAX_SIDE:
        return False
    if len(boxes) < _TILE_MIN_BOXES:
        return False
    hs = sorted((_quad_extent(q)[3] - _quad_extent(q)[1]) * scale for q in boxes)
    page_area = float(max(1, img_shape[0] * img_shape[1]))
    cover = (
        sum(
            (ext[2] - ext[0]) * (ext[3] - ext[1])
            for q in boxes
            for ext in (_quad_extent(q),)
        )
        / page_area
    )
    return hs[len(hs) // 2] <= _TILE_MAX_MEDIAN_H and cover >= _TILE_MIN_TEXT_COVER


def _softmax_rows(z: np.ndarray) -> np.ndarray:
    shifted = z - np.max(z, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def _is_rtl_char(ch: str) -> bool:
    code = ord(ch)
    return (0x0590 <= code <= 0x08FF) or (0xFB1D <= code <= 0xFEFF)


def _visual_to_logical_rtl(text: str) -> str:
    """Convert visual-order RTL OCR readings into logical Unicode order."""
    try:
        from bidi.algorithm import get_display  # type: ignore[import-not-found]

        return str(get_display(text, base_dir="R"))
    except ImportError:
        pass
    except (AttributeError, RuntimeError, TypeError, ValueError):
        logger.debug(
            "python-bidi get_display failed; falling back to built-in RTL reorder",
            exc_info=True,
        )
    # Dependency-free UAX#9-aligned fallback:
    # 1) Reverse visual order and mirror paired brackets in RTL context.
    # 2) Keep embedded LTR runs (including multi-word Latin/number phrases)
    #    in left-to-right character & word order.
    reversed_chars = text[::-1]
    out: list[str] = []
    ltr_buf: list[str] = []

    def _is_ltr_token_char(ch: str) -> bool:
        return ch.isascii() and (ch.isalnum() or ch in "._-+/:%")

    def _flush_ltr() -> None:
        if not ltr_buf:
            return
        trailing: list[str] = []
        while ltr_buf and ltr_buf[-1] == " ":
            trailing.append(ltr_buf.pop())
        out.extend(reversed(ltr_buf))
        out.extend(trailing)
        ltr_buf.clear()

    n = len(reversed_chars)
    for idx, ch in enumerate(reversed_chars):
        if _is_ltr_token_char(ch):
            ltr_buf.append(ch)
        elif (
            ch == " "
            and ltr_buf
            and idx + 1 < n
            and _is_ltr_token_char(reversed_chars[idx + 1])
        ):
            ltr_buf.append(ch)
        else:
            _flush_ltr()
            out.append(_RTL_BRACKET_MIRROR.get(ch, ch))
    _flush_ltr()
    return "".join(out)


def decode_ctc_sequence(
    row_ids: np.ndarray,
    row_conf: np.ndarray,
    *,
    lw: int,
    stride: int,
    chars: Sequence[str],
    visual_rtl: bool = False,
) -> tuple[str, float, list[tuple[float, float]]]:
    """Greedy-decode CTC token IDs and confidences into ``(text, mean_conf, word_spans)``."""
    t_steps = min(int(lw) // max(1, int(stride)), int(row_ids.shape[0]))
    prev = 0
    chars_out: list[str] = []
    confs: list[float] = []
    spans: list[list[int]] = []
    in_word = False
    for k in range(t_steps):
        c = int(row_ids[k])
        if c != 0 and c != prev:
            char_idx = c - 1
            if 0 <= char_idx < len(chars):
                token = chars[char_idx]
                chars_out.append(token)
                if not token.strip():
                    in_word = False
                elif in_word and spans:
                    spans[-1][1] = k
                else:
                    spans.append([k, k])
                    in_word = True
                confs.append(float(row_conf[k]))
        prev = c

    text = "".join(chars_out)
    word_spans: list[tuple[float, float]] = []
    if visual_rtl and any(_is_rtl_char(ch) for ch in text):
        text = _visual_to_logical_rtl(text)
    else:
        wl = float(max(1, lw))
        px = float(stride)
        for a_k, b_k in spans:
            x0 = max(0.0, float(a_k) * px - px) / wl
            x1 = min(wl, float(b_k + 1) * px + px) / wl
            word_spans.append((x0, x1))
    mean_conf = float(sum(confs) / len(confs)) if confs else 0.0
    return text, mean_conf, word_spans


def _is_latin_letter(ch: str) -> bool:
    code = ord(ch)
    return (
        (0x41 <= code <= 0x5A)
        or (0x61 <= code <= 0x7A)
        or (ch.isalpha() and 0x00C0 <= code <= 0x024F)
    )


def _latin_letters(text: str) -> int:
    return sum(1 for ch in text if _is_latin_letter(ch))


def _script_chars(group: int, text: str) -> int:
    count = 0
    for ch in text:
        u = ord(ch)
        if group == 0:
            if (
                (0x41 <= u <= 0x5A)
                or (0x61 <= u <= 0x7A)
                or (0x00C0 <= u <= 0x024F)
                or (0x0370 <= u <= 0x04FF)
            ):
                count += 1
        elif group == 1:
            if (
                (0x3040 <= u <= 0x30FF)
                or (0x3400 <= u <= 0x9FFF)
                or (0xAC00 <= u <= 0xD7AF)
                or (0xF900 <= u <= 0xFAFF)
            ):
                count += 1
        elif group == 2:
            if (
                (0x0590 <= u <= 0x08FF)
                or (0xFB1D <= u <= 0xFDFF)
                or (0xFE70 <= u <= 0xFEFF)
            ):
                count += 1
        else:
            if (
                (0x0900 <= u <= 0x0DFF)
                or (0x0E00 <= u <= 0x0EFF)
                or (0x0F00 <= u <= 0x109F)
                or (0x10A0 <= u <= 0x10FF)
                or (0x0530 <= u <= 0x058F)
                or (0x1200 <= u <= 0x139F)
                or (0x1780 <= u <= 0x17FF)
            ):
                count += 1
    return count


def _latin_lookalike(ch: str, upper: bool) -> str | None:
    mapped = _HOMO_MAP.get(ch)
    if mapped is not None:
        return mapped
    if ch == "т":
        return "T" if upper else "t"
    if ch == "н":
        return "H" if upper else "h"
    if ch == "м":
        return "M" if upper else "m"
    if ch in ("п", "л"):
        return "n"
    if ch == "г":
        return "r"
    return None


def clean_latin(text: str) -> str:
    """Fold lookalike glyphs and non-ASCII decimal digits in Latin/Cyrillic words."""
    lat = _latin_letters(text)
    oth = sum(1 for ch in text if ch.isalpha() and not _is_latin_letter(ch))
    latin_line = lat > 0 and lat >= 2 * oth
    cyr_line = sum(1 for ch in text if 0x0400 <= ord(ch) <= 0x04FF) > lat

    out_words: list[str] = []
    # Match Rust's split(char::is_whitespace): preserve exact whitespace-separated token count.
    words: list[str] = []
    cur: list[str] = []
    for ch in text:
        if ch.isspace():
            words.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    words.append("".join(cur))

    for word in words:
        wl = _latin_letters(word)
        wo = sum(1 for ch in word if ch.isalpha() and not _is_latin_letter(ch))
        upper = sum(1 for ch in word if ch.isupper()) > sum(
            1 for ch in word if ch.islower()
        )
        all_lookalike = wo > 0 and all(
            (not ch.isalpha())
            or _is_latin_letter(ch)
            or (
                _latin_lookalike(ch, upper) is not None
                and not (0x0370 <= ord(ch) <= 0x03FF)
            )
            for ch in word
        )
        cg = sum(1 for ch in word if 0x0370 <= ord(ch) <= 0x04FF)
        fold_cg = cg > 0 and wl >= cg
        fold = latin_line and wo > 0 and (wl >= wo or all_lookalike)

        cyr = sum(1 for ch in word if 0x0400 <= ord(ch) <= 0x04FF)
        lookalikes_only = all(
            ch in _CYR_MAP
            for ch in word
            if ch.isalpha() and not (0x0400 <= ord(ch) <= 0x04FF)
        )
        to_cyr = (cyr >= 2 and cyr > wl + (cg - cyr)) or (
            cyr >= 1 and cyr_line and lookalikes_only
        )

        chars_out: list[str] = []
        for ch in word:
            if to_cyr:
                ch = _CYR_MAP.get(ch, ch)
            elif fold or (fold_cg and 0x0370 <= ord(ch) <= 0x04FF):
                ch = _latin_lookalike(ch, upper) or ch
            u = ord(ch)
            if latin_line:
                replaced = False
                for z in _DIGIT_ZEROS:
                    if z <= u < z + 10:
                        chars_out.append(chr(ord("0") + (u - z)))
                        replaced = True
                        break
                if replaced:
                    continue
            chars_out.append(ch)
        out_words.append("".join(chars_out))
    return " ".join(out_words)


def is_short_token(text: str) -> bool:
    t = text.strip()
    return (
        bool(t)
        and len(t) <= 6
        and not any(ch.isspace() for ch in t)
        and any(ch.isalnum() for ch in t)
    )


def is_junk(text: str, conf: float) -> bool:
    alnum = sum(1 for ch in text if ch.isalnum())
    return alnum == 0 or (alnum <= 2 and conf < 0.8)


def _long_lines(boxes: Sequence[np.ndarray]) -> int:
    count = 0
    for q in boxes:
        x0, y0, x1, y1 = _quad_extent(q)
        dx, dy = x1 - x0, y1 - y0
        if dx >= 30.0 and dx >= 3.0 * dy:
            count += 1
    return count


def _looks_sideways(boxes: Sequence[np.ndarray]) -> bool:
    return len(boxes) >= 15 and float(_long_lines(boxes)) < 0.25 * float(len(boxes))


def _mostly_tall(boxes: Sequence[np.ndarray]) -> bool:
    tall = 0
    for q in boxes:
        x0, y0, x1, y1 = _quad_extent(q)
        if (y1 - y0) > 1.5 * (x1 - x0):
            tall += 1
    return len(boxes) >= 4 and tall * 10 >= len(boxes) * 4


def _otsu_threshold(values: np.ndarray) -> int:
    hist = np.bincount(values.ravel(), minlength=256).astype(np.float64)
    n = max(1.0, float(hist.sum()))
    probs = hist / n
    cum_w = np.cumsum(probs)
    cum_mu = np.cumsum(probs * np.arange(256, dtype=np.float64))
    mu_t = cum_mu[-1]
    denom = cum_w * (1.0 - cum_w)
    valid = denom > 0.0
    sigma = np.full(256, -np.inf, dtype=np.float64)
    sigma[valid] = ((mu_t * cum_w[valid] - cum_mu[valid]) ** 2) / denom[valid]
    return int(np.argmax(sigma))


def _rule_columns(
    gray: np.ndarray,
    xa: int,
    xb: int,
    y0: float,
    y1: float,
    thr: int,
) -> set[int]:
    gh, gw = gray.shape[:2]
    h = y1 - y0
    band = int(math.ceil(0.35 * h))
    top = int(y0)
    bot = int(math.ceil(y1))

    def _inked_share(x: int, ya: int, yb: int) -> float:
        ya_c = max(0, min(gh, ya))
        yb_c = max(0, min(gh, yb))
        if yb_c <= ya_c or x < 0 or x >= gw:
            return 0.0
        col = gray[ya_c:yb_c, x]
        return float(np.count_nonzero(col < thr)) / float(yb_c - ya_c)

    solid = [
        _inked_share(x, top, bot) >= 0.9
        and _inked_share(x, top - band, top) >= 0.8
        and _inked_share(x, bot, bot + band) >= 0.8
        for x in range(xa, xb)
    ]
    max_w = max(3, int(math.ceil(0.15 * h)))
    flank = max(3, int(math.ceil(0.25 * h)))
    out: set[int] = set()
    i = 0
    while i < len(solid):
        if not solid[i]:
            i += 1
            continue
        start = i
        while i < len(solid) and solid[i]:
            i += 1
        rs = xa + start
        re_x = xa + i

        def _blank_side(fr: int, to: int) -> bool:
            if to <= fr:
                return False
            blanks = sum(1 for x in range(fr, to) if _inked_share(x, top, bot) < 0.1)
            return blanks * 2 >= (to - fr)

        if (
            (i - start) <= max_w
            and _blank_side(rs - flank, rs)
            and _blank_side(re_x, re_x + flank)
        ):
            pad = max(2, int(math.ceil(0.06 * h)))
            out.update(range(rs - pad, re_x + pad))
    return out


def split_gutters(img: np.ndarray, boxes: Sequence[np.ndarray]) -> list[np.ndarray]:
    """Split near-horizontal line boxes that span across a multi-column gutter."""
    if len(boxes) < 3:
        return list(boxes)
    if img.ndim == 3:
        gray = img.mean(axis=2).astype(np.uint8)
    else:
        gray = img
    gh, gw = gray.shape[:2]
    ext = [_quad_extent(q) for q in boxes]
    gutter_min = 0.4
    out: list[np.ndarray] = []

    for i, q in enumerate(boxes):
        x0, y0, x1, y1 = ext[i]
        h = y1 - y0
        tilt = abs(float(q[1, 1] - q[0, 1]))
        if h < 6.0 or (x1 - x0) < 4.0 * h or tilt > 0.25 * h:
            out.append(q)
            continue
        ya = max(0, min(gh, int(y0 + 0.15 * h)))
        yb = max(0, min(gh, int(math.ceil(y1 - 0.15 * h))))
        xa = max(0, int(x0))
        xb = min(gw, int(math.ceil(x1)))
        if yb <= ya or xb <= xa:
            out.append(q)
            continue
        patch = gray[ya:yb, xa:xb]
        if int(patch.max()) - int(patch.min()) < 60:
            out.append(q)
            continue
        thr = _otsu_threshold(patch)
        rule = _rule_columns(gray, xa, xb, y0, y1, thr)
        col_ink = np.any(patch < thr, axis=0)
        if rule:
            for rx in rule:
                if xa <= rx < xb:
                    col_ink[rx - xa] = False
        idx = np.nonzero(col_ink)[0]
        if len(idx) < 2:
            out.append(q)
            continue

        cy = 0.5 * (y0 + y1)
        tol = 0.6 * h
        cuts: list[tuple[float, float]] = []
        for g in range(len(idx) - 1):
            if float(idx[g + 1] - idx[g]) <= gutter_min * h:
                continue
            a = float(xa + int(idx[g]) + 1)
            b = float(xa + int(idx[g + 1]))
            left_c = 0
            right_c = 0
            for j, (ex0, ey0, ex1, ey1) in enumerate(ext):
                if j == i:
                    continue
                eh = ey1 - ey0
                if abs(0.5 * (ey0 + ey1) - cy) < 25.0 * h and 0.5 * h < eh < 2.0 * h:
                    if abs(ex0 - b) < tol:
                        left_c += 1
                    if abs(ex1 - a) < tol:
                        right_c += 1
            if (
                left_c < 1
                or right_c < 1
                or (left_c + right_c) < 3
                or (a - x0) < 3.0 * h
            ):
                continue
            margin = max(1, int((b - a) * 0.25))
            sa = int(a + margin)
            sb = int(b - margin)
            if sb <= sa:
                continue
            ok = 0
            bad = 0
            for j, (ex0, ey0, ex1, ey1) in enumerate(ext):
                if j == i:
                    continue
                eh = ey1 - ey0
                if abs(0.5 * (ey0 + ey1) - cy) > 4.0 * h or not (
                    0.5 * h < eh < 2.0 * h
                ):
                    continue
                if ex1 <= sa or ex0 >= sb:
                    ok += 1
                    continue
                ra = max(0, min(gh, int(ey0 + 0.15 * eh)))
                rb = max(0, min(gh, int(math.ceil(ey1 - 0.15 * eh))))
                ca = max(0, min(gw, sa))
                cb = max(0, min(gw, sb))
                if rb > ra and cb > ca:
                    sub = gray[ra:rb, ca:cb] < thr
                    if rule:
                        mask_cols = [
                            c_idx for c_idx in range(ca, cb) if c_idx not in rule
                        ]
                        inked = bool(mask_cols and np.any(gray[ra:rb, mask_cols] < thr))
                    else:
                        inked = bool(np.any(sub))
                else:
                    inked = False
                if inked:
                    bad += 1
                else:
                    ok += 1
            if ok >= 2 and (bad == 0 or (bad == 1 and ok >= 3)):
                cuts.append((a, b))

        if not cuts:
            out.append(q)
            continue
        pad = 0.15 * h
        edges = [x0]
        for a, b in cuts:
            edges.append(a + pad)
            edges.append(b - pad)
        edges.append(x1)
        for k in range(0, len(edges) - 1, 2):
            s_val, e_val = edges[k], edges[k + 1]
            if e_val - s_val > 0.5 * h:
                out.append(
                    np.array(
                        [[s_val, y0], [e_val, y0], [e_val, y1], [s_val, y1]],
                        dtype=np.float32,
                    )
                )
    return out


def _word_boxes(
    text: str,
    spans: Sequence[tuple[float, float]],
    pts: np.ndarray,
) -> tuple[OCRWord, ...]:
    words = text.split()
    if len(words) < 2 or len(words) != len(spans):
        return ()
    p0, p1, p2, p3 = pts[0], pts[1], pts[2], pts[3]
    out: list[OCRWord] = []
    for word, (f0, f1) in zip(words, spans):
        c0 = p0 + (p1 - p0) * f0
        c1 = p0 + (p1 - p0) * f1
        c2 = p3 + (p2 - p3) * f1
        c3 = p3 + (p2 - p3) * f0
        xs = (float(c0[0]), float(c1[0]), float(c2[0]), float(c3[0]))
        ys = (float(c0[1]), float(c1[1]), float(c2[1]), float(c3[1]))
        out.append(
            OCRWord(
                text=word,
                bbox=(min(xs), min(ys), max(xs), max(ys)),
            )
        )
    return tuple(out)


def build_ocr_line(
    quad: np.ndarray,
    *,
    text: str,
    conf: float,
    spans: Sequence[tuple[float, float]],
    group_idx: int,
    recs: Sequence[Any],
    auto_orient: bool,
    flip: bool,
    sideways: bool,
    orig_w: int,
    faint: bool,
) -> OCRLine:
    """Assemble an ``OCRLine`` with oriented quad, projected words, and resolved script."""
    pts = _reading_frame(quad, flip, sideways, orig_w) if auto_orient else quad
    x0, y0, x1, y1 = _quad_extent(pts)
    upright = (
        not flip
        and not sideways
        and not _crop_quad_rotated_tall(quad)
        and float(pts[1, 0]) > float(pts[0, 0])
        and abs(float(pts[1, 1] - pts[0, 1])) < 0.2 * float(pts[1, 0] - pts[0, 0])
    )
    words = _word_boxes(text, spans, pts) if upright else ()
    script_idx = 0 if (0 < group_idx < 4 and recs[group_idx] is recs[0]) else group_idx
    return OCRLine(
        text=text,
        bbox=(
            math.trunc(x0),
            math.trunc(y0),
            math.trunc(x1),
            math.trunc(y1),
        ),
        confidence=float(conf),
        polygon=tuple((float(p[0]), float(p[1])) for p in pts),
        words=words,
        script=(OCRIA_SCRIPT_GROUPS[script_idx] if 0 <= script_idx < 4 else "latin"),
        faint=faint,
    )


def _trigrams(text: str) -> Counter[str]:
    chars = "".join(ch.lower() for ch in text if ch.isalnum())
    if len(chars) < 3:
        return Counter()
    return Counter(chars[i : i + 3] for i in range(len(chars) - 2))


def _cut_text(text: str, at: float, head: bool) -> str:
    n = len(text)
    k = min(n, int(round(max(0.0, min(1.0, at)) * n)))
    boundaries = [i for i in range(n + 1) if i == 0 or i == n or text[i - 1] == " "]
    split_idx = min(boundaries, key=lambda idx: abs(idx - k)) if boundaries else k
    return text[:split_idx] if head else text[split_idx:]


def _dedup_tiled(items: Sequence[tuple[OCRLine, bool]]) -> list[OCRLine]:
    ordered = sorted(items, key=lambda pair: (pair[1], -len(pair[0].text)))
    kept: list[list[Any]] = []  # [OCRLine, cut, trigrams]

    def _overlaps(a: OCRLine, b: OCRLine) -> bool:
        return (
            a.bbox[0] < b.bbox[2]
            and b.bbox[0] < a.bbox[2]
            and a.bbox[1] < b.bbox[3]
            and b.bbox[1] < a.bbox[3]
        )

    def _same_line(a: OCRLine, b: OCRLine) -> bool:
        v = min(a.bbox[3], b.bbox[3]) - max(a.bbox[1], b.bbox[1])
        return v > 0.5 * min(a.height, b.height)

    def _side_by_side(a: OCRLine, b: OCRLine) -> bool:
        tol = 4.0
        ov = a.bbox[0] < b.bbox[2] and b.bbox[0] < a.bbox[2]
        a_sp = a.bbox[0] <= b.bbox[0] + tol and a.bbox[2] >= b.bbox[2] - tol
        b_sp = b.bbox[0] <= a.bbox[0] + tol and b.bbox[2] >= a.bbox[2] - tol
        return ov and not a_sp and not b_sp

    def _agree_in_overlap(a: OCRLine, b: OCRLine) -> bool:
        left, right = (a, b) if a.bbox[0] <= b.bbox[0] else (b, a)
        lw = max(1.0, left.width)
        rw = max(1.0, right.width)
        tail = _cut_text(left.text, (right.bbox[0] - left.bbox[0]) / lw, head=False)
        head = _cut_text(right.text, (left.bbox[2] - right.bbox[0]) / rw, head=True)
        gt, gh = _trigrams(tail), _trigrams(head)
        n_tri = min(sum(gt.values()), sum(gh.values()))
        if n_tri == 0:
            return False
        shared = sum(min(c, gh.get(tri, 0)) for tri, c in gt.items())
        return shared * 2 >= n_tri

    def _stitch(a: OCRLine, b: OCRLine) -> OCRLine:
        left, right = (a, b) if a.bbox[0] <= b.bbox[0] else (b, a)
        seam = 0.5 * (right.bbox[0] + left.bbox[2])
        if left.words and right.words:
            words = tuple(
                [w for w in left.words if 0.5 * (w.bbox[0] + w.bbox[2]) < seam]
                + [w for w in right.words if 0.5 * (w.bbox[0] + w.bbox[2]) >= seam]
            )
            text = " ".join(w.text for w in words)
        else:
            l_txt = _cut_text(
                left.text,
                (seam - left.bbox[0]) / max(1.0, left.width),
                head=True,
            )
            r_txt = _cut_text(
                right.text,
                (seam - right.bbox[0]) / max(1.0, right.width),
                head=False,
            )
            text = f"{l_txt.rstrip()} {r_txt.lstrip()}".strip()
            words = ()
        bbox = (
            min(left.bbox[0], right.bbox[0]),
            min(left.bbox[1], right.bbox[1]),
            max(left.bbox[2], right.bbox[2]),
            max(left.bbox[3], right.bbox[3]),
        )
        nl = float(max(1, len(left.text)))
        nr = float(max(1, len(right.text)))
        conf = (left.confidence * nl + right.confidence * nr) / (nl + nr)
        poly = (
            (bbox[0], bbox[1]),
            (bbox[2], bbox[1]),
            (bbox[2], bbox[3]),
            (bbox[0], bbox[3]),
        )
        return OCRLine(
            text=text,
            bbox=bbox,
            confidence=conf,
            polygon=poly,
            words=words,
            script=left.script,
            faint=False,
        )

    for line, cut in ordered:
        stitched = False
        for slot in kept:
            k_line, k_cut, _ = slot
            if (
                (cut or k_cut)
                and _same_line(line, k_line)
                and _side_by_side(line, k_line)
                and _agree_in_overlap(line, k_line)
            ):
                merged = _stitch(k_line, line)
                slot[0] = merged
                slot[1] = False
                slot[2] = _trigrams(merged.text)
                stitched = True
                break
        if stitched:
            continue
        tri = _trigrams(line.text)
        n_tri = sum(tri.values())
        is_dup = n_tri > 0 and any(
            _overlaps(line, slot[0])
            and sum(min(c, slot[2].get(t, 0)) for t, c in tri.items()) >= 0.6 * n_tri
            for slot in kept
        )
        if not is_dup:
            kept.append([line, cut, tri])
    return [slot[0] for slot in kept]


__all__ = [
    "_ADAPTIVE_MAX_SIDE",
    "_ADAPTIVE_MIN_COVER",
    "_ADAPTIVE_MIN_GAIN",
    "_ADAPTIVE_MIN_H",
    "_ADAPTIVE_MIN_TEXT_H",
    "_ADAPTIVE_QUANTILE",
    "_ADAPTIVE_TARGET_H",
    "_CYR_FROM",
    "_CYR_MAP",
    "_CYR_TO",
    "_DET_DEFAULT_MERGE",
    "_DET_DEFAULT_THRESH",
    "_DET_MIN_SCORE",
    "_DIGIT_ZEROS",
    "_DISPLAY_RATIO",
    "_FAINT_CONF",
    "_FAINT_MAX",
    "_FAINT_THRESH",
    "_HOMO_EXTRA_FROM",
    "_HOMO_EXTRA_TO",
    "_HOMO_FROM",
    "_HOMO_MAP",
    "_HOMO_TO",
    "_LARGE_PIECE_H",
    "_RTL_BRACKET_MIRROR",
    "_SHRINK",
    "_TILE_LARGE_LINE",
    "_TILE_MAX_MEDIAN_H",
    "_TILE_MIN_BOXES",
    "_TILE_MIN_TEXT_COVER",
    "_cut_text",
    "_dedup_tiled",
    "_is_latin_letter",
    "_is_rtl_char",
    "_latin_letters",
    "_latin_lookalike",
    "_long_lines",
    "_looks_sideways",
    "_merge_scales",
    "_mostly_tall",
    "_otsu_threshold",
    "_rule_columns",
    "_script_chars",
    "_softmax_rows",
    "_sort_reading_quads",
    "_trigrams",
    "_visual_to_logical_rtl",
    "_word_boxes",
    "build_ocr_line",
    "clean_latin",
    "compute_adaptive_side",
    "decode_ctc_sequence",
    "extract_detector_boxes",
    "extract_faint_boxes",
    "is_dense_large_page",
    "is_junk",
    "is_short_token",
    "merge_collinear",
    "split_gutters",
]
