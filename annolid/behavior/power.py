"""A priori, post-hoc, and sensitivity statistical power & sample-size analysis.

Provides ARRIVE 2.0-ready sample-size justifications and power curves for
behavioral neuroscience and ethology studies with zero required optional
dependencies (automatically leveraging ``scipy.stats`` for exact noncentral
distributions when available, and falling back to high-accuracy normal /
Patnaik / Cornish-Fisher approximations in lean installations).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Tuple

__all__ = [
    "PowerAnalysisResult",
    "compute_power_analysis",
    "format_power_analysis_markdown",
]

_VALID_TESTS = frozenset({"two_sample_t", "paired_t", "one_way_anova", "logrank"})
_VALID_MODES = frozenset({"sample_size", "power", "sensitivity"})


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(float(x) / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    """Acklam's rational approximation to the standard normal quantile (error < 1.15e-9)."""
    pf = float(p)
    if pf <= 0.0:
        return float("-inf")
    if pf >= 1.0:
        return float("inf")
    if pf == 0.5:
        return 0.0

    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    p_low = 0.02425
    p_high = 1.0 - p_low
    if pf < p_low:
        q = math.sqrt(-2.0 * math.log(pf))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if pf <= p_high:
        q = pf - 0.5
        r = q * q
        return (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
            * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )
    q = math.sqrt(-2.0 * math.log(1.0 - pf))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
    )


def _try_scipy_stats():
    try:
        from scipy import stats as scipy_stats  # type: ignore

        return scipy_stats
    except Exception:
        return None


def _power_t_test(
    *,
    ncp: float,
    df: float,
    alpha: float,
    two_sided: bool,
) -> float:
    if df <= 0.0 or not math.isfinite(ncp):
        return 0.0
    ncp_abs = abs(float(ncp))
    sp = _try_scipy_stats()
    if sp is not None:
        if two_sided:
            t_crit = float(sp.t.ppf(1.0 - alpha / 2.0, df))
            upper = 1.0 - float(sp.nct.cdf(t_crit, df, ncp_abs))
            lower = float(sp.nct.cdf(-t_crit, df, ncp_abs))
            return max(0.0, min(1.0, upper + lower))
        t_crit = float(sp.t.ppf(1.0 - alpha, df))
        return max(0.0, min(1.0, 1.0 - float(sp.nct.cdf(t_crit, df, ncp_abs))))

    # Lean stdlib fallback: Cornish-Fisher t quantile + normal shift approximation.
    z_a = _norm_ppf(1.0 - (alpha / 2.0 if two_sided else alpha))
    t_crit = z_a + (z_a**3 + z_a) / (4.0 * max(df, 1.0))
    # Approximate noncentral t using variance scaling for finite df.
    scale = math.sqrt(1.0 + (t_crit * t_crit) / (2.0 * max(df, 1.0)))
    if two_sided:
        p_hi = 1.0 - _norm_cdf((t_crit - ncp_abs) / scale)
        p_lo = _norm_cdf((-t_crit - ncp_abs) / scale)
        return max(0.0, min(1.0, p_hi + p_lo))
    return max(0.0, min(1.0, 1.0 - _norm_cdf((t_crit - ncp_abs) / scale)))


def _power_one_way_anova(
    *,
    effect_f: float,
    n_per_group: int,
    num_groups: int,
    alpha: float,
) -> float:
    k = max(2, int(num_groups))
    n = max(2, int(n_per_group))
    df1 = float(k - 1)
    df2 = float(k * (n - 1))
    lam = float(k * n) * (abs(float(effect_f)) ** 2)
    sp = _try_scipy_stats()
    if sp is not None:
        f_crit = float(sp.f.ppf(1.0 - alpha, df1, df2))
        return max(0.0, min(1.0, 1.0 - float(sp.ncf.cdf(f_crit, df1, df2, lam))))

    # Lean stdlib fallback: Wilson-Hilferty / Patnaik normal approximation to noncentral F.
    # For F(df1, df2, lam), approximate via transformed chi-square normal approximation.
    z_a = _norm_ppf(1.0 - alpha)
    h1 = 1.0 - 2.0 / (9.0 * df1)
    h2 = 1.0 - 2.0 / (9.0 * df2)
    # Approximate critical F via Wilson-Hilferty cube-root transform.
    s1 = math.sqrt(2.0 / (9.0 * df1))
    s2 = math.sqrt(2.0 / (9.0 * df2))
    # Solve (f^(1/3) * h2 - h1) / sqrt(s1^2 + f^(2/3)*s2^2) = z_a via bisection.
    lo_f, hi_f = 0.01, 500.0
    for _ in range(50):
        mid = 0.5 * (lo_f + hi_f)
        c_mid = mid ** (1.0 / 3.0)
        z_mid = (c_mid * h2 - h1) / math.sqrt(s1 * s1 + (c_mid * c_mid) * s2 * s2)
        if z_mid < z_a:
            lo_f = mid
        else:
            hi_f = mid
    f_crit = 0.5 * (lo_f + hi_f)

    # Patnaik approximation: noncentral chi2(df1, lam) ~ c * chi2(nu)
    c_scale = (df1 + 2.0 * lam) / max(df1 + lam, 1e-9)
    nu = ((df1 + lam) ** 2) / max(df1 + 2.0 * lam, 1e-9)
    scaled_crit = f_crit * df1 / max(df1 + lam, 1e-9)
    c_sc = max(scaled_crit, 1e-9) ** (1.0 / 3.0)
    hn = 1.0 - 2.0 / (9.0 * max(nu, 1.0))
    sn = math.sqrt(2.0 / (9.0 * max(nu, 1.0)))
    z_nc = (c_sc * h2 - hn) / math.sqrt(sn * sn + (c_sc * c_sc) * s2 * s2)
    del c_scale
    return max(0.0, min(1.0, 1.0 - _norm_cdf(z_nc)))


def _power_logrank(
    *,
    hazard_ratio: float,
    n_per_group: int,
    allocation_ratio: float,
    event_fraction: float,
    alpha: float,
    two_sided: bool,
) -> float:
    """Schoenfeld (1981) log-rank power given hazard ratio and expected event fraction."""
    hr = float(hazard_ratio)
    if hr <= 0.0 or not math.isfinite(hr):
        return 0.0
    if abs(math.log(hr)) < 1e-12:
        return alpha
    n1 = max(1.0, float(n_per_group))
    r = max(1e-6, float(allocation_ratio))
    n2 = max(1.0, round(n1 * r))
    p1 = n1 / (n1 + n2)
    p2 = 1.0 - p1
    d_events = (n1 + n2) * max(1e-6, min(1.0, float(event_fraction)))
    z_a = _norm_ppf(1.0 - (alpha / 2.0 if two_sided else alpha))
    ncp = abs(math.log(hr)) * math.sqrt(d_events * p1 * p2)
    if two_sided:
        return max(0.0, min(1.0, (1.0 - _norm_cdf(z_a - ncp)) + _norm_cdf(-z_a - ncp)))
    return max(0.0, min(1.0, 1.0 - _norm_cdf(z_a - ncp)))


def _evaluate_power(
    *,
    test_type: str,
    effect_size: float,
    n_per_group: int,
    num_groups: int,
    allocation_ratio: float,
    event_fraction: float,
    alpha: float,
    two_sided: bool,
) -> float:
    n1 = max(2, int(n_per_group))
    if test_type == "two_sample_t":
        n2 = max(2, int(round(n1 * max(1e-6, float(allocation_ratio)))))
        ncp = abs(float(effect_size)) * math.sqrt((n1 * n2) / float(n1 + n2))
        df = float(n1 + n2 - 2)
        return _power_t_test(ncp=ncp, df=df, alpha=alpha, two_sided=two_sided)
    if test_type == "paired_t":
        ncp = abs(float(effect_size)) * math.sqrt(float(n1))
        df = float(n1 - 1)
        return _power_t_test(ncp=ncp, df=df, alpha=alpha, two_sided=two_sided)
    if test_type == "one_way_anova":
        return _power_one_way_anova(
            effect_f=float(effect_size),
            n_per_group=n1,
            num_groups=num_groups,
            alpha=alpha,
        )
    if test_type == "logrank":
        return _power_logrank(
            hazard_ratio=float(effect_size),
            n_per_group=n1,
            allocation_ratio=allocation_ratio,
            event_fraction=event_fraction,
            alpha=alpha,
            two_sided=two_sided,
        )
    raise ValueError(f"Unsupported test_type: {test_type!r}")


@dataclass(frozen=True)
class PowerAnalysisResult:
    """Structured output for a priori, post-hoc, or sensitivity power analysis."""

    test_type: str
    mode: str
    alpha: float
    target_power: float
    achieved_power: float
    effect_size: float
    effect_size_metric: str
    n_per_group: int
    total_n: int
    num_groups: int
    allocation_ratio: float
    two_sided: bool
    event_fraction: Optional[float]
    power_curve: Tuple[Dict[str, float | int], ...]
    arrive_justification: str
    backend: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": "behavior_power_analysis/v1",
            "test_type": self.test_type,
            "mode": self.mode,
            "alpha": round(float(self.alpha), 6),
            "target_power": round(float(self.target_power), 6),
            "achieved_power": round(float(self.achieved_power), 6),
            "effect_size": round(float(self.effect_size), 6),
            "effect_size_metric": self.effect_size_metric,
            "n_per_group": int(self.n_per_group),
            "total_n": int(self.total_n),
            "num_groups": int(self.num_groups),
            "allocation_ratio": round(float(self.allocation_ratio), 4),
            "two_sided": bool(self.two_sided),
            "event_fraction": (
                round(float(self.event_fraction), 4)
                if self.event_fraction is not None
                else None
            ),
            "power_curve": [dict(p) for p in self.power_curve],
            "arrive_justification": self.arrive_justification,
            "backend": self.backend,
        }


def compute_power_analysis(
    *,
    test_type: str = "two_sample_t",
    mode: str = "sample_size",
    effect_size: Optional[float] = None,
    n_per_group: Optional[int] = None,
    power: float = 0.80,
    alpha: float = 0.05,
    num_groups: int = 2,
    allocation_ratio: float = 1.0,
    two_sided: bool = True,
    event_fraction: float = 0.80,
    max_n_per_group: int = 5000,
) -> PowerAnalysisResult:
    """Compute required sample size, achieved power, or minimum detectable effect (MDE)."""
    t_norm = str(test_type or "two_sample_t").strip().lower()
    m_norm = str(mode or "sample_size").strip().lower()
    if t_norm not in _VALID_TESTS:
        raise ValueError(
            f"Unsupported test_type {test_type!r}. Choose one of {sorted(_VALID_TESTS)}."
        )
    if m_norm not in _VALID_MODES:
        raise ValueError(
            f"Unsupported mode {mode!r}. Choose one of {sorted(_VALID_MODES)}."
        )
    alpha_f = float(alpha)
    if not (0.0 < alpha_f < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}.")
    power_f = float(power)
    if not (0.0 < power_f < 1.0):
        raise ValueError(f"power must be in (0, 1), got {power!r}.")
    alloc_f = float(allocation_ratio)
    if not math.isfinite(alloc_f) or alloc_f <= 0.0:
        raise ValueError(
            f"allocation_ratio must be positive, got {allocation_ratio!r}."
        )
    k_groups = (
        max(3, int(num_groups))
        if t_norm == "one_way_anova"
        else (1 if t_norm == "paired_t" else 2)
    )
    ev_frac = float(event_fraction)
    if t_norm == "logrank" and not (0.0 < ev_frac <= 1.0):
        raise ValueError(f"event_fraction must be in (0, 1], got {event_fraction!r}.")

    metric_label = {
        "two_sample_t": "Cohen's d",
        "paired_t": "Cohen's dz",
        "one_way_anova": "Cohen's f",
        "logrank": "Hazard Ratio (HR)",
    }[t_norm]

    def _validate_effect(val: Optional[float]) -> float:
        if val is None or not math.isfinite(float(val)):
            raise ValueError(
                f"effect_size ({metric_label}) is required for mode={m_norm!r}."
            )
        eff = float(val)
        if t_norm == "logrank":
            if eff <= 0.0 or abs(eff - 1.0) < 1e-9:
                raise ValueError(
                    "For logrank tests, effect_size (Hazard Ratio) must be > 0 and != 1.0."
                )
        elif abs(eff) <= 1e-9:
            raise ValueError(f"effect_size ({metric_label}) must be non-zero.")
        return eff

    solved_n: int
    solved_eff: float
    solved_power: float

    if m_norm == "sample_size":
        solved_eff = _validate_effect(effect_size)
        lo, hi = 2, max(10, int(max_n_per_group))
        p_hi = _evaluate_power(
            test_type=t_norm,
            effect_size=solved_eff,
            n_per_group=hi,
            num_groups=k_groups,
            allocation_ratio=alloc_f,
            event_fraction=ev_frac,
            alpha=alpha_f,
            two_sided=two_sided,
        )
        if p_hi < power_f:
            solved_n = hi
            solved_power = p_hi
        else:
            while lo < hi:
                mid = (lo + hi) // 2
                p_mid = _evaluate_power(
                    test_type=t_norm,
                    effect_size=solved_eff,
                    n_per_group=mid,
                    num_groups=k_groups,
                    allocation_ratio=alloc_f,
                    event_fraction=ev_frac,
                    alpha=alpha_f,
                    two_sided=two_sided,
                )
                if p_mid >= power_f:
                    hi = mid
                else:
                    lo = mid + 1
            solved_n = lo
            solved_power = _evaluate_power(
                test_type=t_norm,
                effect_size=solved_eff,
                n_per_group=solved_n,
                num_groups=k_groups,
                allocation_ratio=alloc_f,
                event_fraction=ev_frac,
                alpha=alpha_f,
                two_sided=two_sided,
            )
    elif m_norm == "power":
        solved_eff = _validate_effect(effect_size)
        if n_per_group is None or int(n_per_group) < 2:
            raise ValueError("n_per_group >= 2 is required for mode='power'.")
        solved_n = int(n_per_group)
        solved_power = _evaluate_power(
            test_type=t_norm,
            effect_size=solved_eff,
            n_per_group=solved_n,
            num_groups=k_groups,
            allocation_ratio=alloc_f,
            event_fraction=ev_frac,
            alpha=alpha_f,
            two_sided=two_sided,
        )
    else:  # sensitivity -> solve for minimum detectable effect size
        if n_per_group is None or int(n_per_group) < 2:
            raise ValueError("n_per_group >= 2 is required for mode='sensitivity'.")
        solved_n = int(n_per_group)
        if t_norm == "logrank":
            lo_e, hi_e = 1.001, 20.0
        else:
            lo_e, hi_e = 1e-4, 10.0
        for _ in range(60):
            mid_e = 0.5 * (lo_e + hi_e)
            p_mid = _evaluate_power(
                test_type=t_norm,
                effect_size=mid_e,
                n_per_group=solved_n,
                num_groups=k_groups,
                allocation_ratio=alloc_f,
                event_fraction=ev_frac,
                alpha=alpha_f,
                two_sided=two_sided,
            )
            if p_mid >= power_f:
                hi_e = mid_e
            else:
                lo_e = mid_e
        solved_eff = hi_e
        solved_power = _evaluate_power(
            test_type=t_norm,
            effect_size=solved_eff,
            n_per_group=solved_n,
            num_groups=k_groups,
            allocation_ratio=alloc_f,
            event_fraction=ev_frac,
            alpha=alpha_f,
            two_sided=two_sided,
        )

    if t_norm == "paired_t":
        total_n = solved_n
    elif t_norm in {"two_sample_t", "logrank"}:
        total_n = solved_n + max(2, int(round(solved_n * alloc_f)))
    else:
        total_n = solved_n * k_groups

    # Build a clean power curve around solved_n
    curve_ns = sorted(
        {
            max(2, int(round(solved_n * mult)))
            for mult in (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
        }
    )
    power_curve: List[Dict[str, float | int]] = []
    for n_pt in curve_ns:
        p_pt = _evaluate_power(
            test_type=t_norm,
            effect_size=solved_eff,
            n_per_group=n_pt,
            num_groups=k_groups,
            allocation_ratio=alloc_f,
            event_fraction=ev_frac,
            alpha=alpha_f,
            two_sided=two_sided,
        )
        power_curve.append({"n_per_group": int(n_pt), "power": round(float(p_pt), 4)})

    side_label = "two-sided" if two_sided else "one-sided"
    test_label = {
        "two_sample_t": f"a {side_label} two-sample t-test",
        "paired_t": f"a {side_label} paired t-test",
        "one_way_anova": f"a {k_groups}-group one-way ANOVA",
        "logrank": f"a {side_label} log-rank survival test (expected event fraction {ev_frac:.0%})",
    }[t_norm]
    if m_norm == "sample_size":
        arrive_text = (
            f"A priori power analysis for {test_label} (alpha = {alpha_f:.3g}, target power = "
            f"{power_f:.0%}, expected {metric_label} = {solved_eff:.3f}) indicated that "
            f"n = {solved_n} subjects per group (total N = {total_n}) is required to achieve "
            f"{solved_power:.1%} statistical power."
        )
    elif m_norm == "sensitivity":
        arrive_text = (
            f"Sensitivity power analysis for {test_label} with n = {solved_n} subjects per group "
            f"(total N = {total_n}, alpha = {alpha_f:.3g}, power = {power_f:.0%}) showed that the "
            f"design can detect a minimum effect size of {metric_label} = {solved_eff:.3f}."
        )
    else:
        arrive_text = (
            f"Power analysis for {test_label} with n = {solved_n} subjects per group "
            f"(total N = {total_n}, alpha = {alpha_f:.3g}, {metric_label} = {solved_eff:.3f}) "
            f"yields {solved_power:.1%} statistical power."
        )

    backend = "scipy" if _try_scipy_stats() is not None else "stdlib_approx"
    return PowerAnalysisResult(
        test_type=t_norm,
        mode=m_norm,
        alpha=alpha_f,
        target_power=power_f,
        achieved_power=solved_power,
        effect_size=solved_eff,
        effect_size_metric=metric_label,
        n_per_group=solved_n,
        total_n=total_n,
        num_groups=k_groups,
        allocation_ratio=alloc_f,
        two_sided=bool(two_sided),
        event_fraction=ev_frac if t_norm == "logrank" else None,
        power_curve=tuple(power_curve),
        arrive_justification=arrive_text,
        backend=backend,
    )


def format_power_analysis_markdown(result: PowerAnalysisResult) -> str:
    """Format a ``PowerAnalysisResult`` as a concise Markdown summary + power curve."""
    lines = [
        f"# Statistical Power Analysis (`{result.test_type}` — {result.mode})",
        "",
        f"- **Effect size ({result.effect_size_metric}):** {result.effect_size:.4f}",
        f"- **Significance level (alpha):** {result.alpha:.4g} ({'two-sided' if result.two_sided else 'one-sided'})",
        f"- **Sample size:** n = {result.n_per_group} / group (total N = {result.total_n}, groups = {result.num_groups})",
        f"- **Achieved power:** {result.achieved_power * 100.0:.2f}% (target {result.target_power * 100.0:.1f}%)",
        f"- **Backend:** `{result.backend}`",
        "",
        "## ARRIVE 2.0 Sample-Size Justification",
        "",
        result.arrive_justification,
        "",
        "## Power Curve",
        "",
        "| n / group | Achieved Power |",
        "| --- | --- |",
    ]
    for pt in result.power_curve:
        lines.append(f"| {pt['n_per_group']} | {float(pt['power']) * 100.0:.1f}% |")
    return "\n".join(lines) + "\n"
