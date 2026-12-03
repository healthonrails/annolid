"""Shared exact linear-sum assignment solver (SciPy with pure-Python Kuhn-Munkres fallback).

This module has zero mandatory third-party imports so it stays safe for lean
``annolid[gui]`` and frozen desktop installs. When ``scipy.optimize`` is
available, it uses ``scipy.optimize.linear_sum_assignment``; otherwise it falls
back to an exact polynomial-time ``O(min(R, C)^2 * (max(R, C) + min(R, C)))``
Kuhn-Munkres (Hungarian) implementation.
"""

from __future__ import annotations

import math
from typing import Any, Sequence


def _kuhn_munkres_dense(
    table: Sequence[Sequence[float]],
    n_rows: int,
    m_cols: int,
) -> list[tuple[int, int]]:
    """Solve rectangular minimum-cost assignment for a dense ``n_rows x m_cols`` matrix.

    Precondition: ``0 < n_rows <= m_cols`` and every entry in ``table`` is finite.
    Returns ``(row_idx, col_idx)`` 0-based pairs for all ``n_rows`` rows.
    """
    # 1-indexed potentials and augmenting path arrays (Jonker-Volgenant / Kuhn-Munkres).
    u = [0.0] * (n_rows + 1)
    v = [0.0] * (m_cols + 1)
    p = [0] * (m_cols + 1)
    way = [0] * (m_cols + 1)

    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = [math.inf] * (m_cols + 1)
        used = [False] * (m_cols + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = math.inf
            j1 = 0
            row_i0 = table[i0 - 1]
            for j in range(1, m_cols + 1):
                if not used[j]:
                    cur = row_i0[j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(m_cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    pairs: list[tuple[int, int]] = []
    for col_1 in range(1, m_cols + 1):
        row_1 = p[col_1]
        if row_1 > 0:
            pairs.append((row_1 - 1, col_1 - 1))
    pairs.sort()
    return pairs


def _solve_dense_table(
    table: list[list[float]],
    n_rows: int,
    m_cols: int,
    *,
    use_scipy: bool = True,
) -> list[tuple[int, int]]:
    if use_scipy:
        try:
            from scipy.optimize import linear_sum_assignment

            row_ind, col_ind = linear_sum_assignment(table)
            return sorted(
                (int(r), int(c)) for r, c in zip(row_ind.tolist(), col_ind.tolist())
            )
        except ImportError:
            pass
    return _kuhn_munkres_dense(table, n_rows, m_cols)


def solve_linear_assignment(
    cost_matrix: Sequence[Sequence[float | None]] | Any,
    *,
    use_scipy: bool = True,
) -> list[tuple[int, int]]:
    """Return optimal ``(row_idx, col_idx)`` pairs for a rectangular cost matrix.

    Accepts a 2D sequence or NumPy array whose cells are finite floats (allowed
    edges) or ``None`` / non-finite floats (forbidden edges). Maximizes the
    number of matched pairs first, and among maximum-cardinality matchings
    minimizes the sum of finite costs. Negative finite costs are handled
    exact-preservingly via an additive shift.
    """
    n_rows_orig = len(cost_matrix)
    if n_rows_orig == 0:
        return []

    rows: list[list[float | None]] = []
    n_cols_orig = 0
    for row in cost_matrix:
        row_list: list[float | None] = []
        for val in row:
            if val is None:
                row_list.append(None)
            else:
                fval = float(val)
                row_list.append(fval if math.isfinite(fval) else None)
        if len(row_list) > n_cols_orig:
            n_cols_orig = len(row_list)
        rows.append(row_list)

    if n_cols_orig <= 0:
        return []

    min_finite_cost = math.inf
    max_finite_cost = -math.inf
    has_forbidden = False
    for row_list in rows:
        if len(row_list) < n_cols_orig:
            has_forbidden = True
        for val in row_list:
            if val is None:
                has_forbidden = True
            else:
                if val < min_finite_cost:
                    min_finite_cost = val
                if val > max_finite_cost:
                    max_finite_cost = val

    if not math.isfinite(min_finite_cost):
        return []

    shift = -min_finite_cost if min_finite_cost < 0.0 else 0.0
    shifted_max = max(0.0, max_finite_cost + shift)

    # Transpose when n_rows_orig > n_cols_orig so the outer loop runs over min(R, C).
    transposed = n_rows_orig > n_cols_orig
    if transposed:
        n_rows, n_cols_real = n_cols_orig, n_rows_orig
    else:
        n_rows, n_cols_real = n_rows_orig, n_cols_orig

    if not has_forbidden:
        table = [
            [
                float(
                    rows[c][r] if transposed else rows[r][c]  # type: ignore[arg-type]
                )
                + shift
                for c in range(n_cols_real)
            ]
            for r in range(n_rows)
        ]
        m_cols = n_cols_real
    else:
        # Any real match strictly beats leaving a row unmatched, while dummy
        # unmatched columns strictly beat forbidden (None/non-finite) edges.
        unmatched_cost = (n_rows + 1) * (shifted_max + 1.0) + 1.0
        forbidden_cost = (n_rows + 2) * unmatched_cost * 10.0
        m_cols = n_cols_real + n_rows

        table = []
        for r in range(n_rows):
            row_costs = [forbidden_cost] * n_cols_real + [unmatched_cost] * n_rows
            for c in range(n_cols_real):
                src_r, src_c = (c, r) if transposed else (r, c)
                raw = rows[src_r][src_c] if src_c < len(rows[src_r]) else None
                if raw is not None:
                    row_costs[c] = raw + shift
            table.append(row_costs)

    raw_pairs = _solve_dense_table(table, n_rows, m_cols, use_scipy=use_scipy)

    selected: list[tuple[int, int]] = []
    for r_idx, c_idx in raw_pairs:
        if c_idx >= n_cols_real:
            continue
        orig_r, orig_c = (c_idx, r_idx) if transposed else (r_idx, c_idx)
        if orig_c < len(rows[orig_r]) and rows[orig_r][orig_c] is not None:
            selected.append((orig_r, orig_c))
    selected.sort()
    return selected


__all__ = ["solve_linear_assignment"]
