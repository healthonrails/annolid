"""Pure statistical inference, descriptive dispersion, and survival analysis engine.

Provides exact and SciPy-backed statistical tests with SciPy-free pure-Python/NumPy
fallbacks so lean Annolid installs match SciPy numerical results without requiring
the optional ``scientific`` extra:

- Descriptive dispersion (linear percentile, mean/SD/SEM/median/IQR)
- One-sample tests vs. chance/baseline (one-sample t-test, Wilcoxon signed-rank,
  exact two-sided binomial test)
- Two-sample Welch's t-test, paired t-test, one-way ANOVA, Type-III two-way ANOVA,
  and split-plot Mixed ANOVA with Greenhouse-Geisser sphericity correction
- Nonparametric Mann-Whitney U (exact small-N DP + tie-corrected normal),
  Wilcoxon signed-rank, Kruskal-Wallis H, and Friedman repeated-measures tests
- Pairwise post-hoc tests (Tukey-Kramer HSD and tie-corrected Dunn's test)
- Rank correlation & concordance (Spearman's rho, Kendall's tau-b, Kendall's W)
- Contingency tables (exact 2x2 Fisher hypergeometric and Pearson chi-square)
- Holm-Bonferroni and Benjamini-Hochberg FDR multiple-comparison adjustments
- Right-censored survival analysis (Kaplan-Meier median latency & Mantel-Cox log-rank)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from statistics import mean, median, stdev
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

try:
    from scipy import stats as _DEFAULT_SCIPY_STATS
except Exception:  # pragma: no cover - optional scientific tier
    _DEFAULT_SCIPY_STATS = None  # type: ignore[assignment]

_scipy_stats = _DEFAULT_SCIPY_STATS

__all__ = [
    "MixedAnovaResult",
    "PostHocComparisonRow",
    "TwoWayAnovaResult",
    "benjamini_hochberg",
    "binomial_test_exact",
    "chi2_contingency_exact",
    "chi2_sf",
    "dispersion",
    "dunn_posthoc",
    "fisher_exact_2x2",
    "friedman_test",
    "holm_bonferroni",
    "kaplan_meier_median",
    "kendall_tau_b",
    "kendall_w",
    "kruskal_wallis_exact",
    "logrank_test",
    "mann_whitney_u_exact",
    "midranks_and_ties",
    "mixed_anova_gg",
    "one_sample_t_test",
    "one_sample_wilcoxon_exact",
    "one_way_anova_exact",
    "paired_t_test",
    "percentile_linear",
    "snedecor_f_sf",
    "spearman_rho",
    "student_t_two_sided_p",
    "studentized_range_sf",
    "tukey_kramer_posthoc",
    "two_way_anova",
    "welch_t_test",
    "wilcoxon_signed_rank_exact",
]


_cohort_namespace: Optional[Mapping[str, Any]] = None


def _register_scipy_stats_namespace(
    namespace: Optional[Mapping[str, Any]],
) -> None:
    """Register a parent-module namespace for ``_scipy_stats`` lookup."""
    global _cohort_namespace
    _cohort_namespace = namespace


def _get_scipy_stats() -> Any:
    """Return active ``scipy.stats``, honoring monkeypatches on stats or cohort."""
    if _scipy_stats is not _DEFAULT_SCIPY_STATS:
        return _scipy_stats
    if _cohort_namespace is not None and "_scipy_stats" in _cohort_namespace:
        cohort_val = _cohort_namespace["_scipy_stats"]
        if cohort_val is not _DEFAULT_SCIPY_STATS:
            return cohort_val
    return _scipy_stats


def percentile_linear(sorted_vals: Sequence[float], q: float) -> float:
    """Compute linear-interpolated quantile ``q`` in ``[0, 1]`` on pre-sorted values."""
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = max(0.0, min(1.0, float(q))) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


def dispersion(values: Sequence[float]) -> Tuple[float, float, float, float, float]:
    """Return ``(mean, sd, sem, median, iqr)`` for non-empty ``values``."""
    if not values:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    ordered = sorted(float(v) for v in values)
    avg = float(mean(ordered))
    med = float(median(ordered))
    if len(ordered) >= 2:
        sd = float(stdev(ordered))
        sem = sd / math.sqrt(len(ordered))
        iqr = percentile_linear(ordered, 0.75) - percentile_linear(ordered, 0.25)
    else:
        sd = 0.0
        sem = 0.0
        iqr = 0.0
    return avg, sd, sem, med, max(0.0, iqr)


def benjamini_hochberg(p_values: Sequence[float]) -> List[float]:
    """Apply Benjamini-Hochberg false discovery rate (FDR) adjustment."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(
        enumerate(max(0.0, min(1.0, float(p))) for p in p_values),
        key=lambda item: item[1],
    )
    adjusted = [1.0] * m
    running_min = 1.0
    for rank_rev in range(m - 1, -1, -1):
        orig_idx, p_val = indexed[rank_rev]
        rank = rank_rev + 1
        q_val = min(running_min, p_val * float(m) / float(rank))
        running_min = q_val
        adjusted[orig_idx] = max(0.0, min(1.0, q_val))
    return adjusted


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    """Apply step-down Holm-Bonferroni family-wise error rate adjustment."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(
        enumerate(max(0.0, min(1.0, float(p))) for p in p_values),
        key=lambda item: item[1],
    )
    adjusted = [1.0] * m
    running_max = 0.0
    for step, (orig_idx, p_val) in enumerate(indexed):
        factor = float(m - step)
        adj = min(1.0, max(running_max, p_val * factor))
        running_max = adj
        adjusted[orig_idx] = max(0.0, min(1.0, adj))
    return adjusted


def _betainc_cf(a: float, b: float, x: float) -> float:
    """Modified Lentz continued fraction for regularized incomplete beta ``I_x(a, b)``."""
    tiny = 1e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, 251):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    return h


def _betainc_reg(a: float, b: float, x: float) -> float:
    """Exact regularized incomplete beta ``I_x(a, b)`` without SciPy."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    if a <= 0.0 or b <= 0.0:
        return 0.0
    if x > (a + 1.0) / (a + b + 2.0):
        return max(0.0, min(1.0, 1.0 - _betainc_reg(b, a, 1.0 - x)))
    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    log_front = a * math.log(x) + b * math.log1p(-x) - lbeta
    if log_front < -740.0:
        return 0.0
    front = math.exp(log_front) / a
    return max(0.0, min(1.0, front * _betainc_cf(a, b, x)))


def _gammaincc_reg(a: float, x: float) -> float:
    """Exact regularized upper incomplete gamma ``Q(a, x)`` without SciPy."""
    if x <= 0.0:
        return 1.0
    if a <= 0.0:
        return 0.0
    lg_a = math.lgamma(a)
    if x < a + 1.0:
        ap = a
        term = 1.0 / a
        total = term
        for _ in range(300):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) < abs(total) * 1e-14:
                break
        log_pref = -x + a * math.log(x) - lg_a
        if log_pref < -740.0:
            return 1.0
        p_lower = total * math.exp(log_pref)
        return max(0.0, min(1.0, 1.0 - p_lower))

    tiny = 1e-30
    b0 = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / (b0 if abs(b0) >= tiny else tiny)
    h = d
    for idx in range(1, 301):
        an = -float(idx) * (float(idx) - a)
        b0 += 2.0
        d = an * d + b0
        if abs(d) < tiny:
            d = tiny
        c = b0 + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    log_pref = -x + a * math.log(x) - lg_a
    if log_pref < -740.0:
        return 0.0
    return max(0.0, min(1.0, math.exp(log_pref) * h))


def student_t_two_sided_p(t_stat: float, df: float) -> float:
    """Two-sided p-value for Student's t distribution with real ``df > 0``."""
    if df <= 0.0 or not math.isfinite(t_stat):
        return 1.0
    t_abs = abs(float(t_stat))
    if t_abs == 0.0:
        return 1.0
    scipy_stats = _get_scipy_stats()
    if scipy_stats is not None:
        return float(max(0.0, min(1.0, 2.0 * scipy_stats.t.sf(t_abs, df))))
    x = float(df) / (float(df) + t_abs * t_abs)
    return _betainc_reg(0.5 * float(df), 0.5, x)


def snedecor_f_sf(f_stat: float, df1: float, df2: float) -> float:
    """Upper-tail survival probability for Snedecor's F(df1, df2) distribution."""
    if df1 <= 0.0 or df2 <= 0.0 or not math.isfinite(f_stat) or f_stat <= 0.0:
        return 1.0
    scipy_stats = _get_scipy_stats()
    if scipy_stats is not None:
        return float(max(0.0, min(1.0, scipy_stats.f.sf(float(f_stat), df1, df2))))
    x = float(df2) / (float(df2) + float(df1) * float(f_stat))
    return _betainc_reg(0.5 * float(df2), 0.5 * float(df1), x)


def chi2_sf(chi2_val: float, df: int) -> float:
    """Upper-tail survival probability for chi-square(df)."""
    x = max(0.0, float(chi2_val))
    if df <= 0 or x == 0.0:
        return 1.0
    scipy_stats = _get_scipy_stats()
    if scipy_stats is not None:
        return float(max(0.0, min(1.0, scipy_stats.chi2.sf(x, df))))
    return _gammaincc_reg(0.5 * float(df), 0.5 * x)


def welch_t_test(x1: np.ndarray, x2: np.ndarray) -> Tuple[float, float]:
    """Compute two-sided Welch's unequal-variance t-test ``(t_stat, p_value)``."""
    arr1 = np.asarray(x1, dtype=np.float64).ravel()
    arr1 = arr1[np.isfinite(arr1)]
    arr2 = np.asarray(x2, dtype=np.float64).ravel()
    arr2 = arr2[np.isfinite(arr2)]
    n1, n2 = len(arr1), len(arr2)
    if n1 < 2 or n2 < 2:
        return 0.0, 1.0
    v1 = float(np.var(arr1, ddof=1))
    v2 = float(np.var(arr2, ddof=1))
    term1 = v1 / float(n1)
    term2 = v2 / float(n2)
    se = math.sqrt(term1 + term2)
    mean_diff = float(np.mean(arr1) - np.mean(arr2))
    if se > 1e-12:
        t_stat = float(mean_diff / se)
        df_denom = (term1 * term1) / float(n1 - 1) + (term2 * term2) / float(n2 - 1)
        df_welch = (
            ((term1 + term2) ** 2) / df_denom
            if df_denom > 1e-24
            else float(n1 + n2 - 2)
        )
        return t_stat, student_t_two_sided_p(t_stat, df_welch)
    if abs(mean_diff) > 1e-12:
        return math.copysign(1e9, mean_diff), 0.0
    return 0.0, 1.0


def midranks_and_ties(values: np.ndarray) -> Tuple[np.ndarray, float]:
    """Return 1-based midranks and tie correction sum ``sum(t^3 - t)``."""
    n = len(values)
    if n == 0:
        return np.empty(0, dtype=np.float64), 0.0
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    ranks = np.empty(n, dtype=np.float64)
    tie_sum = 0.0
    idx = 0
    while idx < n:
        end = idx + 1
        while end < n and sorted_vals[end] == sorted_vals[idx]:
            end += 1
        avg_rank = 0.5 * float(idx + 1 + end)
        ranks[order[idx:end]] = avg_rank
        t_len = end - idx
        if t_len > 1:
            tie_sum += float(t_len * t_len * t_len - t_len)
        idx = end
    return ranks, tie_sum


def one_way_anova_exact(groups: Sequence[np.ndarray]) -> Tuple[float, float]:
    """Compute one-way ANOVA ``(F_stat, p_value)`` with or without SciPy."""
    valid_g: List[np.ndarray] = []
    for g in groups:
        arr = np.asarray(g, dtype=np.float64).ravel()
        arr = arr[np.isfinite(arr)]
        if arr.size >= 1:
            valid_g.append(arr)
    k = len(valid_g)
    n_tot = sum(len(g) for g in valid_g)
    if k < 2 or n_tot <= k:
        return 0.0, 1.0
    all_vals = np.concatenate(valid_g)
    grand_mean = float(np.mean(all_vals))
    ss_between = sum(
        float(len(g)) * ((float(np.mean(g)) - grand_mean) ** 2) for g in valid_g
    )
    ss_within = sum(float(np.sum((g - np.mean(g)) ** 2)) for g in valid_g)
    df1 = float(k - 1)
    df2 = float(n_tot - k)
    if ss_within <= 1e-24:
        return (0.0, 1.0) if ss_between <= 1e-24 else (1e9, 0.0)
    f_stat = (ss_between / df1) / (ss_within / df2)
    if not math.isfinite(f_stat):
        return 0.0, 1.0
    return float(f_stat), snedecor_f_sf(float(f_stat), df1, df2)


def mann_whitney_u_exact(x1: np.ndarray, x2: np.ndarray) -> Tuple[float, float]:
    """Compute two-sided Mann-Whitney U ``(U_stat, p_value)`` with exact small-N DP & tie correction."""
    arr1 = np.asarray(x1, dtype=np.float64).ravel()
    arr1 = arr1[np.isfinite(arr1)]
    arr2 = np.asarray(x2, dtype=np.float64).ravel()
    arr2 = arr2[np.isfinite(arr2)]
    n1, n2 = len(arr1), len(arr2)
    if n1 < 1 or n2 < 1:
        return 0.0, 1.0
    scipy_stats = _get_scipy_stats()
    if scipy_stats is not None:
        try:
            res_u = scipy_stats.mannwhitneyu(arr1, arr2, alternative="two-sided")
            if math.isfinite(float(res_u.statistic)):
                return float(res_u.statistic), float(res_u.pvalue)
        except ValueError:
            return 0.5 * float(n1 * n2), 1.0

    pooled = np.concatenate([arr1, arr2])
    ranks, tie_sum = midranks_and_ties(pooled)
    r1 = float(np.sum(ranks[:n1]))
    u1 = r1 - 0.5 * float(n1 * (n1 + 1))
    n_tot = n1 + n2

    # Exact discrete distribution via dynamic programming when tie-free and N <= 40
    if tie_sum == 0.0 and n_tot <= 40:
        n_small = min(n1, n2)
        max_u = n1 * n2
        dp = [[0] * (max_u + 1) for _ in range(n_small + 1)]
        dp[0][0] = 1
        for item_idx in range(n_tot):
            for c in range(min(item_idx + 1, n_small), 0, -1):
                contrib = item_idx - (c - 1)
                if contrib < 0:
                    continue
                row_prev = dp[c - 1]
                row_cur = dp[c]
                for u_prev in range(max_u - contrib + 1):
                    if row_prev[u_prev]:
                        row_cur[u_prev + contrib] += row_prev[u_prev]
        u_int = int(round(u1))
        u_tail = min(u_int, max_u - u_int)
        total_ways = math.comb(n_tot, n_small)
        p_exact = min(
            1.0, 2.0 * float(sum(dp[n_small][: u_tail + 1])) / float(total_ways)
        )
        return float(u1), p_exact

    # Tie-corrected asymptotic normal with continuity correction
    mu_u = 0.5 * float(n1 * n2)
    tie_term = tie_sum / float(n_tot * (n_tot - 1)) if n_tot > 1 else 0.0
    var_u = (float(n1 * n2) / 12.0) * max(0.0, float(n_tot + 1) - tie_term)
    if var_u <= 1e-24:
        return float(u1), 1.0
    z_num = max(0.0, abs(u1 - mu_u) - 0.5)
    z_u = z_num / math.sqrt(var_u)
    return float(u1), float(math.erfc(z_u / math.sqrt(2.0)))


def kruskal_wallis_exact(groups: Sequence[np.ndarray]) -> Tuple[float, float]:
    """Compute tie-corrected Kruskal-Wallis ``(H_stat, p_value)`` with or without SciPy."""
    valid_g: List[np.ndarray] = []
    for g in groups:
        arr = np.asarray(g, dtype=np.float64).ravel()
        arr = arr[np.isfinite(arr)]
        if arr.size >= 1:
            valid_g.append(arr)
    if len(valid_g) < 2:
        return 0.0, 1.0
    pooled = np.concatenate(valid_g)
    if len(pooled) <= len(valid_g) or float(np.ptp(pooled)) <= 0.0:
        return 0.0, 1.0
    scipy_stats = _get_scipy_stats()
    if scipy_stats is not None:
        try:
            res_kw = scipy_stats.kruskal(*valid_g)
            if math.isfinite(float(res_kw.statistic)):
                return float(res_kw.statistic), float(res_kw.pvalue)
        except ValueError:
            return 0.0, 1.0

    n_tot = len(pooled)
    ranks, tie_sum = midranks_and_ties(pooled)
    denom_ties = float(n_tot * n_tot * n_tot - n_tot)
    if denom_ties <= 0.0 or tie_sum >= denom_ties - 1e-12:
        return 0.0, 1.0
    offset = 0
    sum_sq_over_n = 0.0
    for g in valid_g:
        ng = len(g)
        rg = float(np.sum(ranks[offset : offset + ng]))
        sum_sq_over_n += (rg * rg) / float(ng)
        offset += ng
    h_raw = (12.0 / float(n_tot * (n_tot + 1))) * sum_sq_over_n - 3.0 * float(n_tot + 1)
    tie_corr = 1.0 - (tie_sum / denom_ties)
    h_stat = max(0.0, h_raw / tie_corr)
    return float(h_stat), chi2_sf(float(h_stat), len(valid_g) - 1)


def fisher_exact_2x2(table: np.ndarray) -> float:
    """Two-sided exact Fisher hypergeometric p-value for a 2x2 contingency table."""
    scipy_stats = _get_scipy_stats()
    if scipy_stats is not None:
        try:
            _, p_val = scipy_stats.fisher_exact(table, alternative="two-sided")
            return float(max(0.0, min(1.0, p_val)))
        except (ValueError, TypeError):
            pass
    a, b = int(table[0, 0]), int(table[0, 1])
    c, d = int(table[1, 0]), int(table[1, 1])
    r1 = a + b
    r2 = c + d
    c1 = a + c
    n_tot = r1 + r2
    if n_tot <= 0:
        return 1.0
    k_min = max(0, c1 - r2)
    k_max = min(r1, c1)

    def _log_hypergeom(k_val: int) -> float:
        return (
            math.lgamma(r1 + 1)
            - math.lgamma(k_val + 1)
            - math.lgamma(r1 - k_val + 1)
            + math.lgamma(r2 + 1)
            - math.lgamma(c1 - k_val + 1)
            - math.lgamma(r2 - (c1 - k_val) + 1)
            - (
                math.lgamma(n_tot + 1)
                - math.lgamma(c1 + 1)
                - math.lgamma(n_tot - c1 + 1)
            )
        )

    lp_obs = _log_hypergeom(a)
    total_p = 0.0
    for k_val in range(k_min, k_max + 1):
        lp_k = _log_hypergeom(k_val)
        if lp_k <= lp_obs + 1e-12:
            total_p += math.exp(lp_k)
    return max(0.0, min(1.0, total_p))


def chi2_contingency_exact(table: np.ndarray) -> float:
    """Pearson chi-square contingency test p-value for a R x C table."""
    scipy_stats = _get_scipy_stats()
    if scipy_stats is not None:
        try:
            _, p_val, _, _ = scipy_stats.chi2_contingency(table, correction=False)
            return float(max(0.0, min(1.0, p_val)))
        except (ValueError, TypeError):
            return 1.0
    arr = np.asarray(table, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 2:
        return 1.0
    row_sums = arr.sum(axis=1)
    col_sums = arr.sum(axis=0)
    n_tot = float(row_sums.sum())
    if n_tot <= 0.0 or np.any(row_sums <= 0.0) or np.any(col_sums <= 0.0):
        return 1.0
    expected = np.outer(row_sums, col_sums) / n_tot
    chi2_stat = float(np.sum(((arr - expected) ** 2) / expected))
    df = int((arr.shape[0] - 1) * (arr.shape[1] - 1))
    return chi2_sf(chi2_stat, df)


def kaplan_meier_median(
    times: Sequence[float], events: Sequence[bool]
) -> Optional[float]:
    """Compute Kaplan-Meier median survival/latency time for right-censored data."""
    if not times:
        return None
    pairs = sorted(zip((float(t) for t in times), (bool(e) for e in events)))
    n_at_risk = len(pairs)
    surv = 1.0
    idx = 0
    m = len(pairs)
    while idx < m and n_at_risk > 0:
        t_cur = pairs[idx][0]
        d_j = 0
        c_j = 0
        while idx < m and abs(pairs[idx][0] - t_cur) <= 1e-12:
            if pairs[idx][1]:
                d_j += 1
            else:
                c_j += 1
            idx += 1
        if d_j > 0:
            surv *= 1.0 - float(d_j) / float(n_at_risk)
            if surv <= 0.5 + 1e-12:
                return float(t_cur)
        n_at_risk -= d_j + c_j
    return None


def logrank_test(
    grouped_survival: Mapping[str, Sequence[Tuple[float, bool]]],
    ordered_groups: Sequence[str],
) -> Tuple[float, float]:
    """Compute k-group Mantel-Cox log-rank ``(chi2_stat, p_value)``."""
    k = len(ordered_groups)
    if k < 2:
        return 0.0, 1.0

    obs_records: List[Tuple[float, int, bool]] = []
    n_vec = np.zeros(k, dtype=np.float64)
    for g_idx, g in enumerate(ordered_groups):
        for t, ev in grouped_survival.get(g, ()):
            t_f = float(t)
            if math.isfinite(t_f):
                obs_records.append((t_f, g_idx, bool(ev)))
                n_vec[g_idx] += 1.0

    if not any(ev for _, _, ev in obs_records):
        return 0.0, 1.0

    obs_records.sort(key=lambda item: item[0])
    obs_minus_exp = np.zeros(k - 1, dtype=np.float64)
    cov = np.zeros((k - 1, k - 1), dtype=np.float64)

    idx = 0
    m = len(obs_records)
    while idx < m:
        t_cur = obs_records[idx][0]
        d_vec = np.zeros(k, dtype=np.float64)
        c_vec = np.zeros(k, dtype=np.float64)
        while idx < m and abs(obs_records[idx][0] - t_cur) <= 1e-12:
            _, g_idx, is_ev = obs_records[idx]
            if is_ev:
                d_vec[g_idx] += 1.0
            else:
                c_vec[g_idx] += 1.0
            idx += 1
        n_tot = float(n_vec.sum())
        d_tot = float(d_vec.sum())
        if n_tot > 1.0 and d_tot > 0.0:
            e_vec = n_vec * (d_tot / n_tot)
            obs_minus_exp += (d_vec - e_vec)[: k - 1]
            factor = (d_tot * (n_tot - d_tot)) / (n_tot * n_tot * (n_tot - 1.0))
            if factor > 0.0:
                p_vec = n_vec[: k - 1]
                v_step = -np.outer(p_vec, p_vec) * factor
                for idx_d in range(k - 1):
                    v_step[idx_d, idx_d] = (
                        p_vec[idx_d] * (n_tot - p_vec[idx_d]) * factor
                    )
                cov += v_step
        n_vec -= d_vec + c_vec

    try:
        inv_cov = np.linalg.pinv(cov)
        chi2_stat = float(max(0.0, obs_minus_exp @ inv_cov @ obs_minus_exp))
    except (np.linalg.LinAlgError, ValueError):
        chi2_stat = 0.0
    p_val = chi2_sf(chi2_stat, k - 1)
    return chi2_stat, p_val


def paired_t_test(
    before: Sequence[float] | np.ndarray,
    after: Sequence[float] | np.ndarray,
) -> Tuple[float, float, float, float]:
    """Within-subject paired t-test returning ``(t_stat, p_value, mean_diff, cohens_dz)``."""
    a = np.asarray(before, dtype=np.float64)
    b = np.asarray(after, dtype=np.float64)
    if a.ndim != 1 or b.ndim != 1 or a.size != b.size:
        raise ValueError("before and after must be 1-D sequences of equal length.")
    valid = np.isfinite(a) & np.isfinite(b)
    diff = b[valid] - a[valid]
    n = int(diff.size)
    if n < 2:
        return 0.0, 1.0, float(np.mean(diff)) if n == 1 else 0.0, 0.0
    mean_diff = float(np.mean(diff))
    sd_diff = float(np.std(diff, ddof=1))
    if sd_diff <= 1e-12:
        if abs(mean_diff) <= 1e-12:
            return 0.0, 1.0, 0.0, 0.0
        return (
            math.copysign(float("inf"), mean_diff),
            0.0,
            mean_diff,
            math.copysign(float("inf"), mean_diff),
        )
    t_stat = mean_diff / (sd_diff / math.sqrt(float(n)))
    p_val = student_t_two_sided_p(t_stat, float(n - 1))
    dz = mean_diff / sd_diff
    return float(t_stat), float(max(0.0, min(1.0, p_val))), mean_diff, float(dz)


def wilcoxon_signed_rank_exact(
    before: Sequence[float] | np.ndarray,
    after: Sequence[float] | np.ndarray,
) -> Tuple[float, float]:
    """Two-sided Wilcoxon signed-rank test returning ``(w_stat, p_value)``."""
    a = np.asarray(before, dtype=np.float64)
    b = np.asarray(after, dtype=np.float64)
    if a.ndim != 1 or b.ndim != 1 or a.size != b.size:
        raise ValueError("before and after must be 1-D sequences of equal length.")
    valid = np.isfinite(a) & np.isfinite(b)
    diff = b[valid] - a[valid]
    nz = diff[np.abs(diff) > 1e-12]
    n = int(nz.size)
    if n == 0:
        return 0.0, 1.0

    ranks, tie_sum = midranks_and_ties(np.abs(nz))
    w_plus = float(np.sum(ranks[nz > 0.0]))
    w_minus = float(np.sum(ranks[nz < 0.0]))
    w_stat = min(w_plus, w_minus)

    # Exact distribution when n <= 16 and no ties
    if n <= 16 and tie_sum == 0.0:
        # Dynamic programming over subset sums of {1..n}
        max_sum = n * (n + 1) // 2
        dp = np.zeros(max_sum + 1, dtype=np.int64)
        dp[0] = 1
        for r in range(1, n + 1):
            dp[r:] += dp[:-r]
        target = int(round(w_stat))
        tail = int(np.sum(dp[: target + 1]))
        p_val = min(1.0, 2.0 * float(tail) / float(1 << n))
        return float(w_stat), float(p_val)

    mu = n * (n + 1) / 4.0
    tie_corr = tie_sum / 48.0
    var = n * (n + 1) * (2 * n + 1) / 24.0 - tie_corr
    if var <= 1e-12:
        return float(w_stat), 1.0
    z = (abs(w_plus - mu) - 0.5) / math.sqrt(var)
    p_val = math.erfc(max(0.0, z) / math.sqrt(2.0))
    return float(w_stat), float(max(0.0, min(1.0, p_val)))


def friedman_test(
    conditions_matrix: Sequence[Sequence[float]] | np.ndarray,
) -> Tuple[float, float]:
    """Nonparametric Friedman repeated-measures test across ``k >= 2`` conditions (shape ``n x k``)."""
    mat = np.asarray(conditions_matrix, dtype=np.float64)
    if mat.ndim != 2:
        raise ValueError(
            "conditions_matrix must be a 2-D array of shape (n_subjects, k_conditions)."
        )
    valid_rows = np.all(np.isfinite(mat), axis=1)
    mat = mat[valid_rows]
    n, k = mat.shape
    if n < 2 or k < 2:
        return 0.0, 1.0

    rank_mat = np.zeros_like(mat)
    tie_sum = 0.0
    for i in range(n):
        ranks, row_tie_sum = midranks_and_ties(mat[i])
        rank_mat[i] = ranks
        tie_sum += row_tie_sum

    r_sums = np.sum(rank_mat, axis=0)
    ss_between = float(np.sum((r_sums - 0.5 * n * (k + 1)) ** 2))
    denom = float(n * k * (k + 1)) / 12.0 - tie_sum / float(12 * (k - 1))
    if denom <= 1e-12:
        return 0.0, 1.0
    q_stat = ss_between / denom
    p_val = chi2_sf(q_stat, k - 1)
    return float(q_stat), float(max(0.0, min(1.0, p_val)))


def _json_safe_round(value: float, digits: int = 6) -> Optional[float]:
    val = float(value)
    if not math.isfinite(val):
        return None
    return round(val, digits)


@dataclass(frozen=True)
class TwoWayAnovaResult:
    """Two-way factorial ANOVA (Type-III / OLS sum of squares) for e.g. Genotype x Sex designs."""

    factor_a_levels: Tuple[str, ...]
    factor_b_levels: Tuple[str, ...]
    n_total: int
    df_a: int
    f_a: float
    p_a: float
    partial_eta2_a: float
    df_b: int
    f_b: float
    p_b: float
    partial_eta2_b: float
    df_interaction: int
    f_interaction: float
    p_interaction: float
    partial_eta2_interaction: float
    df_resid: int
    cell_means: Dict[str, float]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "factor_a_levels": list(self.factor_a_levels),
            "factor_b_levels": list(self.factor_b_levels),
            "n_total": int(self.n_total),
            "factor_a": {
                "df": int(self.df_a),
                "f_stat": _json_safe_round(self.f_a, 6),
                "p_value": _json_safe_round(self.p_a, 6),
                "partial_eta2": _json_safe_round(self.partial_eta2_a, 6),
            },
            "factor_b": {
                "df": int(self.df_b),
                "f_stat": _json_safe_round(self.f_b, 6),
                "p_value": _json_safe_round(self.p_b, 6),
                "partial_eta2": _json_safe_round(self.partial_eta2_b, 6),
            },
            "interaction": {
                "df": int(self.df_interaction),
                "f_stat": _json_safe_round(self.f_interaction, 6),
                "p_value": _json_safe_round(self.p_interaction, 6),
                "partial_eta2": _json_safe_round(self.partial_eta2_interaction, 6),
            },
            "df_resid": int(self.df_resid),
            "cell_means": {
                k: _json_safe_round(v, 6) for k, v in self.cell_means.items()
            },
        }


def _ols_sse(X: np.ndarray, y: np.ndarray) -> float:
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    return float(np.sum(resid * resid))


def two_way_anova(
    values: Sequence[float] | np.ndarray,
    factor_a: Sequence[str],
    factor_b: Sequence[str],
) -> TwoWayAnovaResult:
    """Compute Type-III two-way factorial ANOVA (sum-to-zero effect coding, works for unbalanced designs)."""
    y_raw = np.asarray(values, dtype=np.float64)
    fa_raw = [str(v).strip() for v in factor_a]
    fb_raw = [str(v).strip() for v in factor_b]
    if y_raw.ndim != 1 or len(fa_raw) != y_raw.size or len(fb_raw) != y_raw.size:
        raise ValueError("values, factor_a, and factor_b must have equal 1-D lengths.")

    keep = [
        i
        for i in range(y_raw.size)
        if math.isfinite(float(y_raw[i])) and fa_raw[i] and fb_raw[i]
    ]
    y = y_raw[keep]
    fa = [fa_raw[i] for i in keep]
    fb = [fb_raw[i] for i in keep]
    levels_a = sorted(set(fa))
    levels_b = sorted(set(fb))
    if len(levels_a) < 2 or len(levels_b) < 2:
        raise ValueError(
            "Two-way ANOVA requires at least 2 distinct levels in both factor_a and factor_b."
        )

    n = int(y.size)
    a_k, b_k = len(levels_a), len(levels_b)
    df_a = a_k - 1
    df_b = b_k - 1
    df_ab = df_a * df_b
    df_resid = n - a_k * b_k
    if df_resid <= 0:
        raise ValueError(
            f"Two-way ANOVA requires replication (n={n} must exceed {a_k}x{b_k}={a_k * b_k} cells)."
        )

    cell_means: Dict[str, float] = {}
    for la in levels_a:
        for lb in levels_b:
            vals_cell = [float(y[i]) for i in range(n) if fa[i] == la and fb[i] == lb]
            if not vals_cell:
                raise ValueError(
                    f"Two-way ANOVA requires at least one observation in every cell (missing '{la} | {lb}')."
                )
            cell_means[f"{la} | {lb}"] = float(np.mean(vals_cell))

    # Sum-to-zero (deviation) effect coding so Type-III SS equals SSE(drop block) - SSE(full)
    def _effect_code(labels: Sequence[str], levels: Sequence[str]) -> np.ndarray:
        cols = len(levels) - 1
        mat = np.zeros((len(labels), cols), dtype=np.float64)
        idx_map = {lv: idx for idx, lv in enumerate(levels)}
        for row_i, lv in enumerate(labels):
            lv_i = idx_map[lv]
            if lv_i < cols:
                mat[row_i, lv_i] = 1.0
            else:
                mat[row_i, :] = -1.0
        return mat

    X_0 = np.ones((n, 1), dtype=np.float64)
    X_a = _effect_code(fa, levels_a)
    X_b = _effect_code(fb, levels_b)
    X_ab = np.column_stack(
        [X_a[:, i] * X_b[:, j] for i in range(df_a) for j in range(df_b)]
    )

    X_full = np.hstack([X_0, X_a, X_b, X_ab])
    sse_full = _ols_sse(X_full, y)
    ms_resid = sse_full / float(df_resid)

    ss_a = max(0.0, _ols_sse(np.hstack([X_0, X_b, X_ab]), y) - sse_full)
    ss_b = max(0.0, _ols_sse(np.hstack([X_0, X_a, X_ab]), y) - sse_full)
    ss_ab = max(0.0, _ols_sse(np.hstack([X_0, X_a, X_b]), y) - sse_full)

    def _f_p_eta(ss: float, df_num: int) -> Tuple[float, float, float]:
        if ss <= 1e-15 and ms_resid <= 1e-15:
            return 0.0, 1.0, 0.0
        if ms_resid <= 1e-15:
            return float("inf"), 0.0, 1.0
        f_val = (ss / float(df_num)) / ms_resid
        p_val = snedecor_f_sf(f_val, float(df_num), float(df_resid))
        eta2 = ss / (ss + sse_full) if (ss + sse_full) > 1e-15 else 0.0
        return float(f_val), float(max(0.0, min(1.0, p_val))), float(eta2)

    f_a, p_a, eta_a = _f_p_eta(ss_a, df_a)
    f_b, p_b, eta_b = _f_p_eta(ss_b, df_b)
    f_ab, p_ab, eta_ab = _f_p_eta(ss_ab, df_ab)

    return TwoWayAnovaResult(
        factor_a_levels=tuple(levels_a),
        factor_b_levels=tuple(levels_b),
        n_total=n,
        df_a=df_a,
        f_a=f_a,
        p_a=p_a,
        partial_eta2_a=eta_a,
        df_b=df_b,
        f_b=f_b,
        p_b=p_b,
        partial_eta2_b=eta_b,
        df_interaction=df_ab,
        f_interaction=f_ab,
        p_interaction=p_ab,
        partial_eta2_interaction=eta_ab,
        df_resid=df_resid,
        cell_means=cell_means,
    )


def one_sample_t_test(
    values: Sequence[float] | np.ndarray,
    popmean: float = 0.0,
) -> Tuple[float, float, float, float]:
    """Two-sided one-sample t-test vs. ``popmean``, returning ``(t_stat, p_value, mean_diff, cohens_d)``."""
    raw = np.asarray(values, dtype=np.float64).ravel()
    arr = raw[np.isfinite(raw)]
    n = int(arr.size)
    mu0 = float(popmean)
    if n < 2:
        md = float(arr[0] - mu0) if n == 1 else 0.0
        return 0.0, 1.0, md, 0.0
    mean_diff = float(np.mean(arr)) - mu0
    sd = float(np.std(arr, ddof=1))
    if sd <= 1e-12:
        if abs(mean_diff) <= 1e-12:
            return 0.0, 1.0, 0.0, 0.0
        return (
            math.copysign(float("inf"), mean_diff),
            0.0,
            mean_diff,
            math.copysign(float("inf"), mean_diff),
        )
    t_stat = mean_diff / (sd / math.sqrt(float(n)))
    p_val = student_t_two_sided_p(t_stat, float(n - 1))
    cohens_d = mean_diff / sd
    return (
        float(t_stat),
        float(max(0.0, min(1.0, p_val))),
        float(mean_diff),
        float(cohens_d),
    )


def one_sample_wilcoxon_exact(
    values: Sequence[float] | np.ndarray,
    popmean: float = 0.0,
) -> Tuple[float, float]:
    """Two-sided one-sample Wilcoxon signed-rank test against ``popmean``."""
    raw = np.asarray(values, dtype=np.float64).ravel()
    arr = raw[np.isfinite(raw)]
    if arr.size == 0:
        return 0.0, 1.0
    baseline = np.full(arr.shape, float(popmean), dtype=np.float64)
    return wilcoxon_signed_rank_exact(baseline, arr)


def binomial_test_exact(k: int, n: int, p: float = 0.5) -> float:
    """Exact two-sided binomial test p-value for ``k`` successes in ``n`` trials under ``p``."""
    n_i = int(n)
    k_i = int(k)
    p_f = float(p)
    if n_i <= 0:
        return 1.0
    if k_i < 0 or k_i > n_i:
        raise ValueError(f"k={k_i} must lie in [0, {n_i}].")
    if not (0.0 <= p_f <= 1.0):
        raise ValueError(f"p={p_f} must lie in [0, 1].")
    if p_f == 0.0:
        return 1.0 if k_i == 0 else 0.0
    if p_f == 1.0:
        return 1.0 if k_i == n_i else 0.0

    scipy_stats = _get_scipy_stats()
    if scipy_stats is not None and hasattr(scipy_stats, "binomtest"):
        try:
            return float(
                max(0.0, min(1.0, scipy_stats.binomtest(k_i, n_i, p_f).pvalue))
            )
        except (ValueError, TypeError):
            pass

    log_p = math.log(p_f)
    log_q = math.log1p(-p_f)
    lg_n1 = math.lgamma(n_i + 1)

    def _log_pmf(i: int) -> float:
        return (
            lg_n1
            - math.lgamma(i + 1)
            - math.lgamma(n_i - i + 1)
            + float(i) * log_p
            + float(n_i - i) * log_q
        )

    lp_obs = _log_pmf(k_i)
    tol = lp_obs + 1e-11
    total = 0.0
    for i in range(n_i + 1):
        lp_i = _log_pmf(i)
        if lp_i <= tol:
            total += math.exp(lp_i)
    return float(max(0.0, min(1.0, total)))


def spearman_rho(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
) -> Tuple[float, float]:
    """Compute Spearman rank correlation ``(rho, two_sided_p)`` with tie-aware midranks."""
    xa = np.asarray(x, dtype=np.float64).ravel()
    ya = np.asarray(y, dtype=np.float64).ravel()
    if xa.size != ya.size:
        raise ValueError("x and y must have equal length.")
    valid = np.isfinite(xa) & np.isfinite(ya)
    xv = xa[valid]
    yv = ya[valid]
    n = int(xv.size)
    if n < 3:
        return 0.0, 1.0
    rx, _ = midranks_and_ties(xv)
    ry, _ = midranks_and_ties(yv)
    dx = rx - float(np.mean(rx))
    dy = ry - float(np.mean(ry))
    denom = math.sqrt(float(np.sum(dx * dx)) * float(np.sum(dy * dy)))
    if denom <= 1e-15:
        return 0.0, 1.0
    rho = max(-1.0, min(1.0, float(np.sum(dx * dy)) / denom))
    if abs(rho) >= 1.0 - 1e-15:
        return float(rho), 0.0
    t_stat = rho * math.sqrt(float(n - 2) / max(1e-15, 1.0 - rho * rho))
    p_val = student_t_two_sided_p(t_stat, float(n - 2))
    return float(rho), float(max(0.0, min(1.0, p_val)))


def kendall_tau_b(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
) -> Tuple[float, float]:
    """Compute tie-adjusted Kendall's tau-b ``(tau_b, two_sided_p)``."""
    xa = np.asarray(x, dtype=np.float64).ravel()
    ya = np.asarray(y, dtype=np.float64).ravel()
    if xa.size != ya.size:
        raise ValueError("x and y must have equal length.")
    valid = np.isfinite(xa) & np.isfinite(ya)
    xv = xa[valid]
    yv = ya[valid]
    n = int(xv.size)
    if n < 2:
        return 0.0, 1.0

    scipy_stats = _get_scipy_stats()
    if scipy_stats is not None:
        try:
            res = scipy_stats.kendalltau(xv, yv, variant="b")
            stat = float(res.statistic)
            pval = float(res.pvalue)
            if math.isfinite(stat) and math.isfinite(pval):
                return stat, float(max(0.0, min(1.0, pval)))
        except (ValueError, TypeError):
            pass

    concordant = 0
    discordant = 0
    for i in range(n):
        xi, yi = float(xv[i]), float(yv[i])
        for j in range(i + 1, n):
            dx = float(xv[j]) - xi
            dy = float(yv[j]) - yi
            prod = dx * dy
            if prod > 0.0:
                concordant += 1
            elif prod < 0.0:
                discordant += 1

    def _tie_counts(arr: np.ndarray) -> List[int]:
        s = np.sort(arr, kind="mergesort")
        counts: List[int] = []
        idx = 0
        m = len(s)
        while idx < m:
            end = idx + 1
            while end < m and s[end] == s[idx]:
                end += 1
            if end - idx > 1:
                counts.append(end - idx)
            idx = end
        return counts

    t_counts = _tie_counts(xv)
    u_counts = _tie_counts(yv)
    n0 = n * (n - 1) // 2
    n1 = sum(t * (t - 1) // 2 for t in t_counts)
    n2 = sum(u * (u - 1) // 2 for u in u_counts)
    denom_sq = float(n0 - n1) * float(n0 - n2)
    if denom_sq <= 0.0:
        return 0.0, 1.0
    s_stat = float(concordant - discordant)
    tau_b = max(-1.0, min(1.0, s_stat / math.sqrt(denom_sq)))
    if n < 3:
        return float(tau_b), 1.0

    v0 = float(n * (n - 1) * (2 * n + 5))
    vt = float(sum(t * (t - 1) * (2 * t + 5) for t in t_counts))
    vu = float(sum(u * (u - 1) * (2 * u + 5) for u in u_counts))
    v1 = (
        float(sum(t * (t - 1) for t in t_counts))
        * float(sum(u * (u - 1) for u in u_counts))
        / float(2 * n * (n - 1))
    )
    v2 = (
        float(sum(t * (t - 1) * (t - 2) for t in t_counts))
        * float(sum(u * (u - 1) * (u - 2) for u in u_counts))
        / float(9 * n * (n - 1) * (n - 2))
    )
    var_s = (v0 - vt - vu) / 18.0 + v1 + v2
    if var_s <= 1e-15:
        return float(tau_b), 1.0
    z_val = abs(s_stat) / math.sqrt(var_s)
    p_val = math.erfc(z_val / math.sqrt(2.0))
    return float(tau_b), float(max(0.0, min(1.0, p_val)))


def kendall_w(
    ratings_matrix: Sequence[Sequence[float]] | np.ndarray,
) -> Tuple[float, float, float]:
    """Compute tie-corrected Kendall's coefficient of concordance ``(W, chi2, p_value)``.

    ``ratings_matrix`` has shape ``(m_raters_or_assays, n_subjects)``.
    """
    mat = np.asarray(ratings_matrix, dtype=np.float64)
    if mat.ndim != 2:
        raise ValueError(
            "ratings_matrix must be a 2-D array of shape (m_raters, n_subjects)."
        )
    valid_rows = np.all(np.isfinite(mat), axis=1)
    mat = mat[valid_rows]
    m, n = mat.shape
    if m < 2 or n < 2:
        return 0.0, 0.0, 1.0

    rank_mat = np.zeros_like(mat)
    tie_total = 0.0
    for i in range(m):
        ranks, row_ties = midranks_and_ties(mat[i])
        rank_mat[i] = ranks
        tie_total += row_ties

    rank_sums = np.sum(rank_mat, axis=0)
    mean_sum = 0.5 * float(m * (n + 1))
    ss = float(np.sum((rank_sums - mean_sum) ** 2))
    denom = float(m * m * (n**3 - n)) - float(m) * tie_total
    if denom <= 1e-15:
        return 0.0, 0.0, 1.0
    w_val = max(0.0, min(1.0, (12.0 * ss) / denom))
    chi2_stat = float(m * (n - 1)) * w_val
    p_val = chi2_sf(chi2_stat, n - 1)
    return float(w_val), float(chi2_stat), float(max(0.0, min(1.0, p_val)))


def _std_norm_cdf_vec(x: np.ndarray) -> np.ndarray:
    """Vectorized standard normal CDF using ``math.erfc`` (SciPy-free)."""
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    return np.fromiter(
        (0.5 * math.erfc(-float(v) * inv_sqrt2) for v in x.ravel()),
        dtype=np.float64,
        count=x.size,
    ).reshape(x.shape)


def studentized_range_sf(q_stat: float, k: int, df: float) -> float:
    """Upper-tail survival probability ``P(Q_{k, df} >= q_stat)`` for Tukey-Kramer HSD."""
    q = float(q_stat)
    k_i = int(k)
    df_f = float(df)
    if k_i < 2 or df_f <= 0.0 or not math.isfinite(q) or q <= 0.0:
        return 1.0

    scipy_stats = _get_scipy_stats()
    if scipy_stats is not None and hasattr(scipy_stats, "studentized_range"):
        try:
            val = float(scipy_stats.studentized_range.sf(q, k_i, df_f))
            if math.isfinite(val):
                return float(max(0.0, min(1.0, val)))
        except (ValueError, TypeError):
            pass

    if k_i == 2:
        return student_t_two_sided_p(q / math.sqrt(2.0), df_f)

    # Pure-NumPy Gauss-Legendre integration over normal z and chi scale s = sqrt(chi2/df)
    z_nodes, z_weights = np.polynomial.legendre.leggauss(48)
    z_grid = 8.0 * z_nodes  # [-8, 8]
    z_w = 8.0 * z_weights
    phi_z = np.exp(-0.5 * z_grid * z_grid) / math.sqrt(2.0 * math.pi)
    cdf_z = _std_norm_cdf_vec(z_grid)

    def _range_cdf_fixed_s(q_eff: float) -> float:
        diff = np.clip(cdf_z - _std_norm_cdf_vec(z_grid - q_eff), 0.0, 1.0)
        val = float(k_i) * float(np.sum(z_w * phi_z * np.power(diff, k_i - 1)))
        return max(0.0, min(1.0, val))

    if df_f >= 500.0:
        return float(max(0.0, min(1.0, 1.0 - _range_cdf_fixed_s(q))))

    # Integrate over u = log(s) where s = sqrt(chi2_df / df), density in u:
    # f(u) = 2 * (df/2)^(df/2) / Gamma(df/2) * exp(df * u - (df/2) * exp(2u))
    half_df = 0.5 * df_f
    log_norm = math.log(2.0) + half_df * math.log(half_df) - math.lgamma(half_df)
    sd_u = 1.0 / math.sqrt(max(1.0, 2.0 * df_f))
    u_lo = max(-4.5, -7.0 * sd_u)
    u_hi = min(3.5, 7.0 * sd_u)
    u_nodes, u_weights = np.polynomial.legendre.leggauss(36)
    u_grid = 0.5 * (u_hi - u_lo) * u_nodes + 0.5 * (u_hi + u_lo)
    u_w = 0.5 * (u_hi - u_lo) * u_weights

    cdf_total = 0.0
    for u_val, w_u in zip(u_grid.tolist(), u_w.tolist()):
        s_val = math.exp(u_val)
        log_dens = log_norm + df_f * u_val - half_df * (s_val * s_val)
        if log_dens < -60.0:
            continue
        cdf_total += w_u * math.exp(log_dens) * _range_cdf_fixed_s(q * s_val)
    return float(max(0.0, min(1.0, 1.0 - cdf_total)))


@dataclass(frozen=True)
class PostHocComparisonRow:
    """Single pairwise post-hoc comparison row (Tukey-Kramer HSD or Dunn's test)."""

    group_a: str
    group_b: str
    test: str
    diff: float
    se: float
    stat: float
    p_raw: float
    p_adj: float
    effect_size: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "group_a": self.group_a,
            "group_b": self.group_b,
            "test": self.test,
            "diff": round(float(self.diff), 6),
            "se": round(float(self.se), 6),
            "stat": round(float(self.stat), 6),
            "p_raw": round(float(self.p_raw), 6),
            "p_adj": round(float(self.p_adj), 6),
            "effect_size": (
                round(float(self.effect_size), 6)
                if self.effect_size is not None and math.isfinite(self.effect_size)
                else None
            ),
        }


def tukey_kramer_posthoc(
    groups: Sequence[Sequence[float] | np.ndarray],
    group_names: Optional[Sequence[str]] = None,
) -> List[PostHocComparisonRow]:
    """Pairwise Tukey-Kramer HSD post-hoc comparisons following one-way ANOVA."""
    cleaned: List[Tuple[str, np.ndarray]] = []
    for idx, g in enumerate(groups):
        arr = np.asarray(g, dtype=np.float64).ravel()
        arr = arr[np.isfinite(arr)]
        if arr.size >= 1:
            name = (
                str(group_names[idx])
                if (group_names is not None and idx < len(group_names))
                else f"group_{idx + 1}"
            )
            cleaned.append((name, arr))
    k = len(cleaned)
    n_tot = sum(int(arr.size) for _, arr in cleaned)
    df_within = n_tot - k
    if k < 2 or df_within <= 0:
        return []

    ss_within = sum(
        float(np.sum((arr - float(np.mean(arr))) ** 2)) for _, arr in cleaned
    )
    ms_within = ss_within / float(df_within)
    sd_pooled = math.sqrt(max(0.0, ms_within))
    hedges_j = 1.0 - 3.0 / max(1.0, 4.0 * float(df_within) - 1.0)

    rows: List[PostHocComparisonRow] = []
    for i in range(k):
        name_a, arr_a = cleaned[i]
        ma = float(np.mean(arr_a))
        na = float(arr_a.size)
        for j in range(i + 1, k):
            name_b, arr_b = cleaned[j]
            mb = float(np.mean(arr_b))
            nb = float(arr_b.size)
            diff = ma - mb
            se = math.sqrt(max(0.0, 0.5 * ms_within * (1.0 / na + 1.0 / nb)))
            if se <= 1e-15:
                q_stat = 0.0 if abs(diff) <= 1e-15 else 1e9
                p_adj = 1.0 if abs(diff) <= 1e-15 else 0.0
                p_raw = p_adj
            else:
                q_stat = abs(diff) / se
                p_adj = studentized_range_sf(q_stat, k, float(df_within))
                p_raw = student_t_two_sided_p(q_stat / math.sqrt(2.0), float(df_within))
            g_eff = (
                (diff / sd_pooled) * hedges_j
                if sd_pooled > 1e-15
                else (0.0 if abs(diff) <= 1e-15 else None)
            )
            rows.append(
                PostHocComparisonRow(
                    group_a=name_a,
                    group_b=name_b,
                    test="tukey_kramer",
                    diff=float(diff),
                    se=float(se),
                    stat=float(q_stat),
                    p_raw=float(p_raw),
                    p_adj=float(p_adj),
                    effect_size=g_eff,
                )
            )
    return rows


def dunn_posthoc(
    groups: Sequence[Sequence[float] | np.ndarray],
    group_names: Optional[Sequence[str]] = None,
    *,
    p_adjust: str = "holm",
) -> List[PostHocComparisonRow]:
    """Pairwise tie-corrected Dunn's post-hoc test following Kruskal-Wallis."""
    cleaned: List[Tuple[str, np.ndarray]] = []
    for idx, g in enumerate(groups):
        arr = np.asarray(g, dtype=np.float64).ravel()
        arr = arr[np.isfinite(arr)]
        if arr.size >= 1:
            name = (
                str(group_names[idx])
                if (group_names is not None and idx < len(group_names))
                else f"group_{idx + 1}"
            )
            cleaned.append((name, arr))
    k = len(cleaned)
    if k < 2:
        return []
    pooled = np.concatenate([arr for _, arr in cleaned])
    n_tot = int(pooled.size)
    if n_tot <= k:
        return []

    ranks, tie_sum = midranks_and_ties(pooled)
    mean_ranks: List[float] = []
    sizes: List[int] = []
    offset = 0
    for _, arr in cleaned:
        ng = int(arr.size)
        mean_ranks.append(float(np.mean(ranks[offset : offset + ng])))
        sizes.append(ng)
        offset += ng

    var_factor = float(n_tot * (n_tot + 1)) / 12.0 - tie_sum / float(12 * (n_tot - 1))
    raw_entries: List[Tuple[str, str, float, float, float, float, float]] = []
    for i in range(k):
        for j in range(i + 1, k):
            diff = mean_ranks[i] - mean_ranks[j]
            se = math.sqrt(
                max(0.0, var_factor * (1.0 / float(sizes[i]) + 1.0 / float(sizes[j])))
            )
            if se <= 1e-15:
                z_stat = 0.0
                p_raw = 1.0
            else:
                z_stat = abs(diff) / se
                p_raw = float(math.erfc(z_stat / math.sqrt(2.0)))
            r_eff = z_stat / math.sqrt(float(sizes[i] + sizes[j]))
            raw_entries.append(
                (cleaned[i][0], cleaned[j][0], diff, se, z_stat, p_raw, r_eff)
            )

    raw_ps = [entry[5] for entry in raw_entries]
    method = str(p_adjust or "holm").strip().lower()
    if method == "holm":
        adj_ps = holm_bonferroni(raw_ps)
    elif method in {"bh", "fdr", "fdr_bh"}:
        adj_ps = benjamini_hochberg(raw_ps)
    elif method == "bonferroni":
        m = float(len(raw_ps))
        adj_ps = [min(1.0, p * m) for p in raw_ps]
    elif method == "none":
        adj_ps = list(raw_ps)
    else:
        raise ValueError(
            f"Unsupported p_adjust {p_adjust!r}; expected holm, bh, bonferroni, or none."
        )

    return [
        PostHocComparisonRow(
            group_a=ga,
            group_b=gb,
            test=f"dunn_{method}",
            diff=float(diff),
            se=float(se),
            stat=float(z_stat),
            p_raw=float(p_raw),
            p_adj=float(p_adj),
            effect_size=float(r_eff),
        )
        for (ga, gb, diff, se, z_stat, p_raw, r_eff), p_adj in zip(raw_entries, adj_ps)
    ]


@dataclass(frozen=True)
class MixedAnovaResult:
    """Split-plot Mixed ANOVA (1 between-subject factor x 1 within-subject factor) with GG correction."""

    between_levels: Tuple[str, ...]
    within_levels: Tuple[str, ...]
    n_subjects: int
    df_between: int
    df_subject_error: int
    f_between: float
    p_between: float
    partial_eta2_between: float
    df_within: int
    df_within_error: int
    f_within: float
    p_within: float
    p_within_gg: float
    partial_eta2_within: float
    df_interaction: int
    f_interaction: float
    p_interaction: float
    p_interaction_gg: float
    partial_eta2_interaction: float
    gg_epsilon: float
    cell_means: Dict[str, float]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "between_levels": list(self.between_levels),
            "within_levels": list(self.within_levels),
            "n_subjects": int(self.n_subjects),
            "gg_epsilon": _json_safe_round(self.gg_epsilon, 6),
            "between": {
                "df_num": int(self.df_between),
                "df_den": int(self.df_subject_error),
                "f_stat": _json_safe_round(self.f_between, 6),
                "p_value": _json_safe_round(self.p_between, 6),
                "partial_eta2": _json_safe_round(self.partial_eta2_between, 6),
            },
            "within": {
                "df_num": int(self.df_within),
                "df_den": int(self.df_within_error),
                "f_stat": _json_safe_round(self.f_within, 6),
                "p_value": _json_safe_round(self.p_within, 6),
                "p_value_gg": _json_safe_round(self.p_within_gg, 6),
                "partial_eta2": _json_safe_round(self.partial_eta2_within, 6),
            },
            "interaction": {
                "df_num": int(self.df_interaction),
                "df_den": int(self.df_within_error),
                "f_stat": _json_safe_round(self.f_interaction, 6),
                "p_value": _json_safe_round(self.p_interaction, 6),
                "p_value_gg": _json_safe_round(self.p_interaction_gg, 6),
                "partial_eta2": _json_safe_round(self.partial_eta2_interaction, 6),
            },
            "cell_means": {
                k: _json_safe_round(v, 6) for k, v in self.cell_means.items()
            },
        }


def mixed_anova_gg(
    values: Sequence[float] | np.ndarray,
    subject_ids: Sequence[str],
    between_groups: Sequence[str],
    within_levels: Sequence[str],
) -> MixedAnovaResult:
    """Compute split-plot Mixed ANOVA (Between x Within) with Greenhouse-Geisser correction.

    Each subject must belong to one between-subject group and have complete observations
    across all within-subject levels (repeated cell values for the same subject/level are
    averaged before constructing the subject-by-within matrix).
    """
    y_raw = np.asarray(values, dtype=np.float64).ravel()
    s_raw = [str(v).strip() for v in subject_ids]
    g_raw = [str(v).strip() for v in between_groups]
    w_raw = [str(v).strip() for v in within_levels]
    if not (y_raw.size == len(s_raw) == len(g_raw) == len(w_raw)):
        raise ValueError(
            "values, subject_ids, between_groups, and within_levels must have equal length."
        )

    subj_group: Dict[str, str] = {}
    subj_cells: Dict[Tuple[str, str], List[float]] = {}
    all_within: set[str] = set()
    for val, sid, grp, wlv in zip(y_raw.tolist(), s_raw, g_raw, w_raw):
        if not math.isfinite(val) or not sid or not grp or not wlv:
            continue
        prev_g = subj_group.get(sid)
        if prev_g is not None and prev_g != grp:
            raise ValueError(
                f"Subject '{sid}' is assigned to multiple between-subject groups ({prev_g!r}, {grp!r})."
            )
        subj_group[sid] = grp
        all_within.add(wlv)
        subj_cells.setdefault((sid, wlv), []).append(float(val))

    w_levels = sorted(all_within)
    b_k = len(w_levels)
    if b_k < 2:
        raise ValueError("Mixed ANOVA requires at least 2 within-subject levels.")

    complete_subjects = sorted(
        sid for sid in subj_group if all((sid, wlv) in subj_cells for wlv in w_levels)
    )
    groups_present = sorted({subj_group[sid] for sid in complete_subjects})
    a_k = len(groups_present)
    n_subj = len(complete_subjects)
    if a_k < 2:
        raise ValueError("Mixed ANOVA requires at least 2 between-subject groups.")
    if n_subj <= a_k:
        raise ValueError(
            f"Mixed ANOVA requires more complete subjects ({n_subj}) than groups ({a_k})."
        )

    # Build N x b subject-by-within matrix
    mat = np.zeros((n_subj, b_k), dtype=np.float64)
    g_idx_of = {g: idx for idx, g in enumerate(groups_present)}
    subj_g_idx = np.zeros(n_subj, dtype=np.int64)
    for r_i, sid in enumerate(complete_subjects):
        subj_g_idx[r_i] = g_idx_of[subj_group[sid]]
        for c_j, wlv in enumerate(w_levels):
            mat[r_i, c_j] = float(np.mean(subj_cells[(sid, wlv)]))

    # Cell means & marginal means
    cell_means_mat = np.zeros((a_k, b_k), dtype=np.float64)
    group_counts = np.zeros(a_k, dtype=np.int64)
    cell_means_dict: Dict[str, float] = {}
    for g_i, g_name in enumerate(groups_present):
        mask = subj_g_idx == g_i
        group_counts[g_i] = int(np.sum(mask))
        if group_counts[g_i] < 1:
            raise ValueError(f"Group '{g_name}' has no complete subjects.")
        c_means = np.mean(mat[mask], axis=0)
        cell_means_mat[g_i] = c_means
        for c_j, w_name in enumerate(w_levels):
            cell_means_dict[f"{g_name} | {w_name}"] = float(c_means[c_j])

    grand_mean = float(np.mean(mat))
    subj_means = np.mean(mat, axis=1)
    within_means = np.mean(mat, axis=0)
    group_means = np.array(
        [float(np.mean(subj_means[subj_g_idx == g_i])) for g_i in range(a_k)],
        dtype=np.float64,
    )

    # Between-subjects SS
    ss_between = float(b_k) * float(
        np.sum(group_counts.astype(np.float64) * ((group_means - grand_mean) ** 2))
    )
    ss_subj_err = float(b_k) * float(
        np.sum((subj_means - group_means[subj_g_idx]) ** 2)
    )

    # Within-subjects SS (subject-centered residuals)
    # Use Type-I/classic split-plot decomposition matching Pingouin / ezANOVA:
    # SS_W = N * sum((y_.j - y_..)^2), SS_AB = sum_g n_g * sum_j (y_gj - y_g. - y_.j + y_..)^2,
    # SS_W_err = sum_i sum_j (y_ij - y_i. - y_g(i)j + y_g(i).)^2
    ss_within = float(n_subj) * float(np.sum((within_means - grand_mean) ** 2))
    ss_inter = 0.0
    for g_i in range(a_k):
        inter_dev = cell_means_mat[g_i] - group_means[g_i] - within_means + grand_mean
        ss_inter += float(group_counts[g_i]) * float(np.sum(inter_dev * inter_dev))

    resid_mat = np.zeros_like(mat)
    for r_i in range(n_subj):
        g_i = int(subj_g_idx[r_i])
        resid_mat[r_i] = (
            mat[r_i] - subj_means[r_i] - cell_means_mat[g_i] + group_means[g_i]
        )
    ss_within_err = float(np.sum(resid_mat * resid_mat))

    df_between = a_k - 1
    df_subj_err = n_subj - a_k
    df_within = b_k - 1
    df_inter = (a_k - 1) * (b_k - 1)
    df_within_err = (n_subj - a_k) * (b_k - 1)

    # Pooled within-group covariance matrix S for Greenhouse-Geisser epsilon
    if b_k == 2:
        gg_eps = 1.0
    else:
        cov_pool = np.zeros((b_k, b_k), dtype=np.float64)
        for g_i in range(a_k):
            g_rows = mat[subj_g_idx == g_i]
            centered = g_rows - np.mean(g_rows, axis=0, keepdims=True)
            cov_pool += centered.T @ centered
        cov_pool /= float(df_subj_err)
        c_mat = np.eye(b_k, dtype=np.float64) - (1.0 / float(b_k)) * np.ones(
            (b_k, b_k), dtype=np.float64
        )
        s_tilde = c_mat @ cov_pool @ c_mat
        tr_s = float(np.trace(s_tilde))
        tr_s2 = float(np.sum(s_tilde * s_tilde))
        if tr_s2 <= 1e-24:
            gg_eps = 1.0
        else:
            raw_eps = (tr_s * tr_s) / (float(b_k - 1) * tr_s2)
            gg_eps = max(1.0 / float(b_k - 1), min(1.0, raw_eps))

    def _f_p_eta(
        ss_eff: float, df_num: int, ss_err: float, df_den: int, eps: float = 1.0
    ) -> Tuple[float, float, float, float]:
        ms_err = ss_err / float(df_den) if df_den > 0 else 0.0
        eta2 = ss_eff / (ss_eff + ss_err) if (ss_eff + ss_err) > 1e-15 else 0.0
        if ss_eff <= 1e-15 and ms_err <= 1e-15:
            return 0.0, 1.0, 1.0, 0.0
        if ms_err <= 1e-15:
            return float("inf"), 0.0, 0.0, 1.0
        f_val = (ss_eff / float(df_num)) / ms_err
        p_raw = snedecor_f_sf(f_val, float(df_num), float(df_den))
        p_gg = snedecor_f_sf(f_val, float(df_num) * eps, float(df_den) * eps)
        return (
            float(f_val),
            float(max(0.0, min(1.0, p_raw))),
            float(max(0.0, min(1.0, p_gg))),
            float(eta2),
        )

    f_bet, p_bet, _, eta_bet = _f_p_eta(
        ss_between, df_between, ss_subj_err, df_subj_err
    )
    f_wit, p_wit, p_wit_gg, eta_wit = _f_p_eta(
        ss_within, df_within, ss_within_err, df_within_err, eps=gg_eps
    )
    f_int, p_int, p_int_gg, eta_int = _f_p_eta(
        ss_inter, df_inter, ss_within_err, df_within_err, eps=gg_eps
    )

    return MixedAnovaResult(
        between_levels=tuple(groups_present),
        within_levels=tuple(w_levels),
        n_subjects=n_subj,
        df_between=df_between,
        df_subject_error=df_subj_err,
        f_between=f_bet,
        p_between=p_bet,
        partial_eta2_between=eta_bet,
        df_within=df_within,
        df_within_error=df_within_err,
        f_within=f_wit,
        p_within=p_wit,
        p_within_gg=p_wit_gg,
        partial_eta2_within=eta_wit,
        df_interaction=df_inter,
        f_interaction=f_int,
        p_interaction=p_int,
        p_interaction_gg=p_int_gg,
        partial_eta2_interaction=eta_int,
        gg_epsilon=float(gg_eps),
        cell_means=cell_means_dict,
    )


# Backward-compatible underscore aliases used by cohort.py and existing callers/tests.
_percentile_linear = percentile_linear
_dispersion = dispersion
_benjamini_hochberg = benjamini_hochberg
_student_t_two_sided_p = student_t_two_sided_p
_snedecor_f_sf = snedecor_f_sf
_chi2_sf_fallback = chi2_sf
_midranks_and_ties = midranks_and_ties
_one_way_anova_exact = one_way_anova_exact
_mann_whitney_u_exact = mann_whitney_u_exact
_kruskal_wallis_exact = kruskal_wallis_exact
_fisher_exact_2x2 = fisher_exact_2x2
_chi2_contingency_exact = chi2_contingency_exact
_kaplan_meier_median = kaplan_meier_median
_logrank_test = logrank_test
_welch_t_test = welch_t_test
