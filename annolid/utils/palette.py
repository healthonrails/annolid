"""Perceptually distinguishable color palettes with CIEDE2000 farthest-point expansion.

Preserves Annolid's first 8 high-contrast instance colors so existing projects
keep identical styling, extends the base palette to 28 perceptually distinct
RGB colors, and grows monotonically at runtime when a project has more than 28
instances/tracks.

Implemented with pure Python + NumPy (no SciPy/scikit-image dependency) so lean
GUI installs and frozen bundles remain self-contained.
"""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple

import numpy as np

__all__ = [
    "BASE_INSTANCE_PALETTE_RGB",
    "EXTENDED_INSTANCE_PALETTE_RGB",
    "ciede2000_distance",
    "rgb_to_lab",
    "get_instance_color_rgb",
    "get_instance_color_bgr",
    "get_instance_palette_rgb",
    "get_instance_palette_bgr",
]

# Existing 8 canonical Annolid pose-instance RGB colors (unchanged for compatibility).
BASE_INSTANCE_PALETTE_RGB: Tuple[Tuple[int, int, int], ...] = (
    (0, 229, 255),  # 0: cyan
    (255, 179, 0),  # 1: amber
    (255, 64, 129),  # 2: magenta
    (105, 240, 174),  # 3: emerald
    (179, 136, 255),  # 4: violet
    (255, 110, 64),  # 5: coral
    (64, 196, 255),  # 6: sky
    (255, 238, 88),  # 7: yellow
)

# 20 additional high-contrast RGB colors chosen for perceptual separation
# across dark and bright video backgrounds (L* in [45, 85], C* >= 38).
_EXTRA_20_PALETTE_RGB: Tuple[Tuple[int, int, int], ...] = (
    (46, 125, 255),  # 8: royal blue
    (239, 68, 68),  # 9: crimson
    (132, 204, 22),  # 10: lime
    (232, 121, 249),  # 11: orchid
    (20, 184, 166),  # 12: teal
    (249, 115, 22),  # 13: tangerine
    (99, 102, 241),  # 14: indigo
    (244, 114, 182),  # 15: rose
    (34, 197, 94),  # 16: kelly green
    (234, 179, 8),  # 17: gold
    (168, 85, 247),  # 18: purple
    (6, 182, 212),  # 19: turquoise
    (251, 146, 60),  # 20: apricot
    (59, 130, 246),  # 21: cobalt
    (190, 242, 100),  # 22: chartreuse
    (225, 29, 72),  # 23: ruby
    (45, 212, 191),  # 24: seafoam
    (192, 132, 252),  # 25: lavender
    (253, 186, 116),  # 26: peach
    (125, 211, 252),  # 27: ice blue
)

EXTENDED_INSTANCE_PALETTE_RGB: Tuple[Tuple[int, int, int], ...] = (
    BASE_INSTANCE_PALETTE_RGB + _EXTRA_20_PALETTE_RGB
)


def rgb_to_lab(rgb: Sequence[float]) -> Tuple[float, float, float]:
    """Convert an sRGB triplet in ``[0, 255]`` to CIE L*a*b* (D65)."""
    r = max(0.0, min(255.0, float(rgb[0]))) / 255.0
    g = max(0.0, min(255.0, float(rgb[1]))) / 255.0
    b = max(0.0, min(255.0, float(rgb[2]))) / 255.0

    def _linearize(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    rl, gl, bl = _linearize(r), _linearize(g), _linearize(b)
    # sRGB -> XYZ (D65)
    x = (rl * 0.4124564 + gl * 0.3575761 + bl * 0.1804375) / 0.95047
    y = rl * 0.2126729 + gl * 0.7151522 + bl * 0.0721750
    z = (rl * 0.0193339 + gl * 0.1191920 + bl * 0.9503041) / 1.08883

    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0

    def _f(t: float) -> float:
        return t ** (1.0 / 3.0) if t > eps else (kappa * t + 16.0) / 116.0

    fx, fy, fz = _f(x), _f(y), _f(z)
    l_star = 116.0 * fy - 16.0
    a_star = 500.0 * (fx - fy)
    b_star = 200.0 * (fy - fz)
    return l_star, a_star, b_star


def _rgb_array_to_lab(rgb_arr: np.ndarray) -> np.ndarray:
    """Vectorized sRGB [0, 255] -> CIE L*a*b* (D65) conversion."""
    c = np.clip(rgb_arr.astype(np.float64), 0.0, 255.0) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    x = (
        lin[:, 0] * 0.4124564 + lin[:, 1] * 0.3575761 + lin[:, 2] * 0.1804375
    ) / 0.95047
    y = lin[:, 0] * 0.2126729 + lin[:, 1] * 0.7151522 + lin[:, 2] * 0.0721750
    z = (
        lin[:, 0] * 0.0193339 + lin[:, 1] * 0.1191920 + lin[:, 2] * 0.9503041
    ) / 1.08883

    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0

    def _f(t: np.ndarray) -> np.ndarray:
        return np.where(
            t > eps, np.cbrt(np.maximum(t, 0.0)), (kappa * t + 16.0) / 116.0
        )

    fx, fy, fz = _f(x), _f(y), _f(z)
    return np.stack([116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)], axis=1)


def _ciede2000_batch(lab_candidates: np.ndarray, lab_ref: np.ndarray) -> np.ndarray:
    """Compute CIEDE2000 distance from each row of ``lab_candidates`` to ``lab_ref``."""
    l1 = lab_candidates[:, 0]
    a1 = lab_candidates[:, 1]
    b1 = lab_candidates[:, 2]
    l2, a2, b2 = float(lab_ref[0]), float(lab_ref[1]), float(lab_ref[2])

    c1 = np.hypot(a1, b1)
    c2 = math.hypot(a2, b2)
    c_bar = 0.5 * (c1 + c2)
    c_bar7 = c_bar**7
    g = 0.5 * (1.0 - np.sqrt(c_bar7 / (c_bar7 + 25.0**7)))

    a1p = (1.0 + g) * a1
    a2p = (1.0 + g) * a2
    c1p = np.hypot(a1p, b1)
    c2p = np.hypot(a2p, b2)

    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0

    dl_p = l2 - l1
    dc_p = c2p - c1p

    c_prod = c1p * c2p
    dh_raw = h2p - h1p
    dh_p = np.where(
        c_prod == 0.0,
        0.0,
        np.where(
            np.abs(dh_raw) <= 180.0,
            dh_raw,
            np.where(dh_raw > 180.0, dh_raw - 360.0, dh_raw + 360.0),
        ),
    )
    d_big_h_p = 2.0 * np.sqrt(np.maximum(c_prod, 0.0)) * np.sin(np.radians(0.5 * dh_p))

    l_bar_p = 0.5 * (l1 + l2)
    c_bar_p = 0.5 * (c1p + c2p)

    h_sum = h1p + h2p
    h_diff = np.abs(h1p - h2p)
    h_bar_p = np.where(
        c_prod == 0.0,
        h_sum,
        np.where(
            h_diff <= 180.0,
            0.5 * h_sum,
            np.where(h_sum < 360.0, 0.5 * (h_sum + 360.0), 0.5 * (h_sum - 360.0)),
        ),
    )

    t_term = (
        1.0
        - 0.17 * np.cos(np.radians(h_bar_p - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * h_bar_p))
        + 0.32 * np.cos(np.radians(3.0 * h_bar_p + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * h_bar_p - 63.0))
    )

    d_theta = 30.0 * np.exp(-(((h_bar_p - 275.0) / 25.0) ** 2))
    c_bar_p7 = c_bar_p**7
    r_c = 2.0 * np.sqrt(c_bar_p7 / (c_bar_p7 + 25.0**7))
    l_shift = (l_bar_p - 50.0) ** 2
    s_l = 1.0 + (0.015 * l_shift) / np.sqrt(20.0 + l_shift)
    s_c = 1.0 + 0.045 * c_bar_p
    s_h = 1.0 + 0.015 * c_bar_p * t_term
    r_t = -np.sin(np.radians(2.0 * d_theta)) * r_c

    term_l = dl_p / s_l
    term_c = dc_p / s_c
    term_h = d_big_h_p / s_h
    return np.sqrt(
        np.maximum(
            0.0,
            term_l * term_l + term_c * term_c + term_h * term_h + r_t * term_c * term_h,
        )
    )


def ciede2000_distance(
    rgb_a: Sequence[float],
    rgb_b: Sequence[float],
) -> float:
    """Return perceptual CIEDE2000 color distance between two RGB triplets."""
    lab_a = np.asarray([rgb_to_lab(rgb_a)], dtype=np.float64)
    lab_b = np.asarray(rgb_to_lab(rgb_b), dtype=np.float64)
    return float(_ciede2000_batch(lab_a, lab_b)[0])


class _DynamicPaletteCache:
    """Monotonically growing RGB palette using greedy CIEDE2000 farthest-point sampling."""

    def __init__(self) -> None:
        self._colors: List[Tuple[int, int, int]] = list(EXTENDED_INSTANCE_PALETTE_RGB)
        self._candidate_rgb: np.ndarray | None = None
        self._candidate_lab: np.ndarray | None = None
        self._min_dists: np.ndarray | None = None

    def _ensure_candidate_pool(self) -> None:
        if self._candidate_rgb is not None:
            return
        # Deterministic 12x12x12 sRGB lattice filtered to L* in [45, 85] and C* >= 38
        # so every generated track color stays crisp over dark and bright video.
        grid_vals = np.linspace(16, 250, 12, dtype=np.int32)
        rr, gg, bb = np.meshgrid(grid_vals, grid_vals, grid_vals, indexing="ij")
        rgb_grid = np.stack([rr.ravel(), gg.ravel(), bb.ravel()], axis=1)
        lab_grid = _rgb_array_to_lab(rgb_grid)
        chroma = np.hypot(lab_grid[:, 1], lab_grid[:, 2])
        mask = (lab_grid[:, 0] >= 45.0) & (lab_grid[:, 0] <= 85.0) & (chroma >= 38.0)
        self._candidate_rgb = rgb_grid[mask]
        self._candidate_lab = lab_grid[mask]

        min_d = np.full(len(self._candidate_lab), np.inf, dtype=np.float64)
        for existing in self._colors:
            ref_lab = np.asarray(rgb_to_lab(existing), dtype=np.float64)
            d = _ciede2000_batch(self._candidate_lab, ref_lab)
            min_d = np.minimum(min_d, d)
        self._min_dists = min_d

    def ensure_size(self, count: int) -> None:
        target = max(0, int(count))
        if target <= len(self._colors):
            return
        self._ensure_candidate_pool()
        assert self._candidate_rgb is not None
        assert self._candidate_lab is not None
        assert self._min_dists is not None

        while len(self._colors) < target:
            if len(self._candidate_lab) == 0:
                # Defensive fallback if pool were somehow empty.
                idx = len(self._colors)
                hue_angle = (idx * 137.508) % 360.0
                rad = math.radians(hue_angle)
                self._colors.append(
                    (
                        int(round(128 + 95 * math.cos(rad))),
                        int(round(128 + 95 * math.cos(rad - 2.094))),
                        int(round(128 + 95 * math.cos(rad + 2.094))),
                    )
                )
                continue
            best_idx = int(np.argmax(self._min_dists))
            if float(self._min_dists[best_idx]) <= 1e-6:
                # Pool exhausted — deterministically synthesize golden-angle color.
                idx = len(self._colors)
                hue_angle = (idx * 137.508) % 360.0
                rad = math.radians(hue_angle)
                rgb_new = (
                    int(round(140 + 95 * math.cos(rad))),
                    int(round(140 + 95 * math.cos(rad - 2.094))),
                    int(round(140 + 95 * math.cos(rad + 2.094))),
                )
                self._colors.append(rgb_new)
                continue
            rgb_tuple = (
                int(self._candidate_rgb[best_idx, 0]),
                int(self._candidate_rgb[best_idx, 1]),
                int(self._candidate_rgb[best_idx, 2]),
            )
            self._colors.append(rgb_tuple)
            chosen_lab = self._candidate_lab[best_idx]
            d_new = _ciede2000_batch(self._candidate_lab, chosen_lab)
            self._min_dists = np.minimum(self._min_dists, d_new)

    def color_rgb(self, index: int) -> Tuple[int, int, int]:
        idx = max(0, int(index))
        self.ensure_size(idx + 1)
        return self._colors[idx]

    def palette_rgb(self, count: int) -> Tuple[Tuple[int, int, int], ...]:
        n = max(0, int(count))
        self.ensure_size(n)
        return tuple(self._colors[:n])


_GLOBAL_PALETTE = _DynamicPaletteCache()


def get_instance_color_rgb(index: int) -> Tuple[int, int, int]:
    """Return a deterministic, perceptually distinct RGB tuple for ``index``."""
    return _GLOBAL_PALETTE.color_rgb(index)


def get_instance_color_bgr(index: int) -> Tuple[int, int, int]:
    """Return a deterministic, perceptually distinct BGR tuple for OpenCV rendering."""
    r, g, b = _GLOBAL_PALETTE.color_rgb(index)
    return (b, g, r)


def get_instance_palette_rgb(count: int) -> Tuple[Tuple[int, int, int], ...]:
    """Return ``count`` perceptually distinct RGB colors."""
    return _GLOBAL_PALETTE.palette_rgb(count)


def get_instance_palette_bgr(count: int) -> Tuple[Tuple[int, int, int], ...]:
    """Return ``count`` perceptually distinct BGR colors."""
    return tuple((b, g, r) for r, g, b in _GLOBAL_PALETTE.palette_rgb(count))
