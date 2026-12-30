"""Cohort-level statistical aggregation & interactive offline HTML5 reporting
for spatial zone, kinematics, pose-kinematics, and freezing assays.

Bridges multi-video outputs from ``GenericZoneEngine``, ``kinematics_stats``,
``pose_kinematics``, and ``pixel_freezing`` (or tidy wide cohort tables) into
publication-ready group comparisons (Welch t / one-way ANOVA, Mann-Whitney U /
Kruskal-Wallis, BH-FDR, Hedges' g, Cliff's delta, Tukey-Kramer & Dunn-Holm
post-hoc) and a self-contained interactive offline HTML5 report with zero CDN
dependencies.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
from dataclasses import dataclass, field
import html
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from annolid.behavior.stats import (
    benjamini_hochberg,
    dunn_posthoc,
    kruskal_wallis_exact,
    mann_whitney_u_exact,
    one_way_anova_exact,
    tukey_kramer_posthoc,
    welch_t_test,
)
from annolid.utils.atomic_io import atomic_write_json, atomic_write_text


def _hedges_g(x1: np.ndarray, x2: np.ndarray) -> float:
    """Small-sample bias-corrected Hedges' g standardized mean difference (x1 - x2)."""
    a = np.asarray(x1, dtype=np.float64).ravel()
    b = np.asarray(x2, dtype=np.float64).ravel()
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return 0.0
    v1 = float(np.var(a, ddof=1))
    v2 = float(np.var(b, ddof=1))
    df = n1 + n2 - 2
    sp2 = ((n1 - 1) * v1 + (n2 - 1) * v2) / float(df)
    if sp2 <= 1e-18:
        return 0.0
    d = (float(np.mean(a)) - float(np.mean(b))) / math.sqrt(sp2)
    j = 1.0 - (3.0 / float(4 * df - 1)) if df > 1 else 1.0
    return float(d * j)


def _cliffs_delta(x1: np.ndarray, x2: np.ndarray) -> float:
    """Nonparametric Cliff's delta effect size in [-1, 1] for x1 vs x2."""
    a = np.asarray(x1, dtype=np.float64).ravel()
    b = np.asarray(x2, dtype=np.float64).ravel()
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if a.size == 0 or b.size == 0:
        return 0.0
    diff = a[:, None] - b[None, :]
    greater = int(np.sum(diff > 0.0))
    less = int(np.sum(diff < 0.0))
    return float((greater - less) / float(a.size * b.size))


def _bootstrap_mean_diff_ci(
    x1: np.ndarray,
    x2: np.ndarray,
    *,
    n_boot: int = 1000,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[float, float, float]:
    """Bootstrap percentile 95% CI for mean(x1) - mean(x2)."""
    a = np.asarray(x1, dtype=np.float64).ravel()
    b = np.asarray(x2, dtype=np.float64).ravel()
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if a.size == 0 or b.size == 0:
        return 0.0, 0.0, 0.0
    obs = float(np.mean(a) - np.mean(b))
    if a.size == 1 and b.size == 1:
        return obs, obs, obs
    gen = rng if rng is not None else np.random.default_rng(42)
    n_iter = max(50, int(n_boot))
    idx1 = gen.integers(0, a.size, size=(n_iter, a.size))
    idx2 = gen.integers(0, b.size, size=(n_iter, b.size))
    diffs = np.mean(a[idx1], axis=1) - np.mean(b[idx2], axis=1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return obs, float(lo), float(hi)


__all__ = [
    "AssayCohortComparison",
    "AssayCohortGroupSummary",
    "AssayCohortReport",
    "AssaySessionSpec",
    "analyze_assay_cohort",
    "extract_metrics_from_assay_artifact",
    "load_assay_cohort_manifest",
    "render_assay_cohort_html",
    "render_assay_cohort_markdown",
    "write_assay_cohort_bundle",
]

_GROUP_PALETTE = (
    "#2563eb",
    "#ea580c",
    "#16a34a",
    "#9333ea",
    "#0891b2",
    "#dc2626",
    "#ca8a04",
    "#4f46e5",
)


@dataclass(frozen=True)
class AssaySessionSpec:
    """One subject/session artifact belonging to an experimental group."""

    session_id: str
    group: str
    source_path: Optional[Path] = None
    metrics: Dict[str, float] = field(default_factory=dict)
    subject_id: str = ""
    metadata: Dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class AssayCohortGroupSummary:
    group: str
    metric: str
    n: int
    mean: float
    sd: float
    sem: float
    median: float
    q25: float
    q75: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "group": self.group,
            "metric": self.metric,
            "n": int(self.n),
            "mean": round(float(self.mean), 6),
            "sd": round(float(self.sd), 6),
            "sem": round(float(self.sem), 6),
            "median": round(float(self.median), 6),
            "q25": round(float(self.q25), 6),
            "q75": round(float(self.q75), 6),
        }


@dataclass(frozen=True)
class AssayCohortComparison:
    metric: str
    groups: Tuple[str, ...]
    parametric_test: str
    parametric_stat: float
    p_parametric: float
    q_parametric_bh: float
    nonparametric_test: str
    nonparametric_stat: float
    p_nonparametric: float
    q_nonparametric_bh: float
    hedges_g: Optional[float] = None
    cliffs_delta: Optional[float] = None
    mean_diff: Optional[float] = None
    mean_diff_ci95_low: Optional[float] = None
    mean_diff_ci95_high: Optional[float] = None
    tukey_posthoc: Tuple[Dict[str, Any], ...] = ()
    dunn_posthoc: Tuple[Dict[str, Any], ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "metric": self.metric,
            "groups": list(self.groups),
            "parametric_test": self.parametric_test,
            "parametric_stat": round(float(self.parametric_stat), 6)
            if math.isfinite(self.parametric_stat)
            else None,
            "p_parametric": round(float(self.p_parametric), 6),
            "q_parametric_bh": round(float(self.q_parametric_bh), 6),
            "nonparametric_test": self.nonparametric_test,
            "nonparametric_stat": round(float(self.nonparametric_stat), 6)
            if math.isfinite(self.nonparametric_stat)
            else None,
            "p_nonparametric": round(float(self.p_nonparametric), 6),
            "q_nonparametric_bh": round(float(self.q_nonparametric_bh), 6),
            "hedges_g": round(float(self.hedges_g), 6)
            if self.hedges_g is not None and math.isfinite(self.hedges_g)
            else None,
            "cliffs_delta": round(float(self.cliffs_delta), 6)
            if self.cliffs_delta is not None and math.isfinite(self.cliffs_delta)
            else None,
            "mean_diff": round(float(self.mean_diff), 6)
            if self.mean_diff is not None and math.isfinite(self.mean_diff)
            else None,
            "mean_diff_ci95_low": round(float(self.mean_diff_ci95_low), 6)
            if self.mean_diff_ci95_low is not None
            and math.isfinite(self.mean_diff_ci95_low)
            else None,
            "mean_diff_ci95_high": round(float(self.mean_diff_ci95_high), 6)
            if self.mean_diff_ci95_high is not None
            and math.isfinite(self.mean_diff_ci95_high)
            else None,
            "tukey_posthoc": [dict(r) for r in self.tukey_posthoc],
            "dunn_posthoc": [dict(r) for r in self.dunn_posthoc],
        }


@dataclass(frozen=True)
class AssayCohortReport:
    title: str
    groups: Tuple[str, ...]
    metrics: Tuple[str, ...]
    session_rows: Tuple[Dict[str, Any], ...]
    group_summaries: Tuple[AssayCohortGroupSummary, ...]
    comparisons: Tuple[AssayCohortComparison, ...]
    warnings: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": "assay_cohort_report/v1",
            "title": self.title,
            "groups": list(self.groups),
            "metrics": list(self.metrics),
            "session_count": len(self.session_rows),
            "session_rows": [dict(r) for r in self.session_rows],
            "group_summaries": [g.to_dict() for g in self.group_summaries],
            "comparisons": [c.to_dict() for c in self.comparisons],
            "warnings": list(self.warnings),
        }


def _finite_float(value: Any) -> Optional[float]:
    if isinstance(value, bool) or value is None:
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _flatten_numeric_dict(
    payload: Mapping[str, Any],
    *,
    prefix: str = "",
    skip_keys: frozenset[str] = frozenset(
        {
            "fps",
            "px_per_cm",
            "total_frames",
            "frame_count",
            "start_frame",
            "end_frame",
            "schema",
            "version",
            "width",
            "height",
        }
    ),
) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for raw_k, raw_v in payload.items():
        key = str(raw_k).strip()
        if not key or key.lower() in skip_keys:
            continue
        full_k = f"{prefix}{key}" if prefix else key
        num = _finite_float(raw_v)
        if num is not None:
            out[full_k] = num
        elif isinstance(raw_v, Mapping):
            # Pull well-known summary containers cleanly
            if key in {"assay_indices", "summary", "metrics", "totals", "global"}:
                nested_prefix = "" if key in {"assay_indices", "summary"} else f"{key}_"
                out.update(_flatten_numeric_dict(raw_v, prefix=nested_prefix))
            elif key == "instances" and len(raw_v) == 1:
                only_val = next(iter(raw_v.values()))
                if isinstance(only_val, Mapping):
                    out.update(_flatten_numeric_dict(only_val, prefix=""))
    return out


def extract_metrics_from_assay_artifact(path: str | Path) -> Dict[str, float]:
    """Extract numeric behavioral/spatial/kinematic/freezing metrics from a JSON or CSV artifact."""
    src = Path(path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Assay artifact not found: {src}")

    suffix = src.suffix.lower()
    if suffix == ".json":
        data = json.loads(src.read_text(encoding="utf-8"))
        if not isinstance(data, Mapping):
            return {}
        return _flatten_numeric_dict(data)

    if suffix in {".csv", ".tsv"}:
        delim = "\t" if suffix == ".tsv" else ","
        with src.open("r", encoding="utf-8-sig", newline="") as fh:
            rows = list(csv.DictReader(fh, delimiter=delim))
        if not rows:
            return {}
        # Case 1: key/value metric table (columns like metric/value or index/value)
        cols_lower = {str(c).strip().lower(): c for c in rows[0].keys() if c}
        if "metric" in cols_lower and "value" in cols_lower:
            m_col, v_col = cols_lower["metric"], cols_lower["value"]
            out: Dict[str, float] = {}
            for r in rows:
                k = str(r.get(m_col) or "").strip()
                v = _finite_float(r.get(v_col))
                if k and v is not None:
                    out[k] = v
            return out
        # Case 2: per-zone table (column 'zone' or 'zone_label') -> prefix each numeric column by zone
        zone_col = cols_lower.get("zone") or cols_lower.get("zone_label")
        if zone_col and len(rows) >= 1:
            out = {}
            for r in rows:
                z_name = str(r.get(zone_col) or "").strip()
                if not z_name:
                    continue
                for col, val in r.items():
                    if col == zone_col or not col:
                        continue
                    cl = str(col).strip().lower()
                    if cl in {"instance_name", "subject", "session_id", "group"}:
                        continue
                    v = _finite_float(val)
                    if v is not None:
                        out[f"{z_name}_{col}"] = v
            return out
        # Case 3: single-row or multi-row summary table -> average numeric columns
        acc: Dict[str, List[float]] = defaultdict(list)
        skip_cols = {
            "frame",
            "frame_number",
            "timestamp",
            "timestamp_s",
            "instance_name",
            "subject",
            "session_id",
            "group",
        }
        for r in rows:
            for col, val in r.items():
                if not col or str(col).strip().lower() in skip_cols:
                    continue
                v = _finite_float(val)
                if v is not None:
                    acc[str(col).strip()].append(v)
        return {k: float(np.mean(vs)) for k, vs in acc.items() if vs}

    raise ValueError(f"Unsupported assay artifact format: {src.suffix}")


def load_assay_cohort_manifest(manifest_path: str | Path) -> List[AssaySessionSpec]:
    """Load an assay cohort manifest CSV (columns: ``session_id``, ``group``, ``source_path`` or metric columns)."""
    src = Path(manifest_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Assay cohort manifest not found: {src}")
    with src.open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return []
    specs: List[AssaySessionSpec] = []
    reserved = {
        "session_id",
        "recording_id",
        "group",
        "source_path",
        "artifact_path",
        "path",
        "subject_id",
        "animal_id",
        "cage",
        "sex",
    }
    for idx, row in enumerate(rows):
        sid = str(
            row.get("session_id") or row.get("recording_id") or f"session_{idx + 1}"
        ).strip()
        grp = str(row.get("group") or "ungrouped").strip()
        raw_p = str(
            row.get("source_path") or row.get("artifact_path") or row.get("path") or ""
        ).strip()
        src_path: Optional[Path] = None
        if raw_p:
            p_obj = Path(raw_p).expanduser()
            src_path = p_obj if p_obj.is_absolute() else (src.parent / p_obj).resolve()
        inline_metrics: Dict[str, float] = {}
        meta: Dict[str, str] = {}
        for k, v in row.items():
            if not k:
                continue
            kl = k.strip().lower()
            if kl in reserved:
                if (
                    kl in {"cage", "sex", "subject_id", "animal_id"}
                    and str(v or "").strip()
                ):
                    meta[kl] = str(v).strip()
                continue
            num = _finite_float(v)
            if num is not None:
                inline_metrics[k.strip()] = num
            elif str(v or "").strip():
                meta[k.strip()] = str(v).strip()
        subj = str(row.get("subject_id") or row.get("animal_id") or sid).strip()
        specs.append(
            AssaySessionSpec(
                session_id=sid,
                group=grp,
                source_path=src_path,
                metrics=inline_metrics,
                subject_id=subj,
                metadata=meta,
            )
        )
    return specs


def analyze_assay_cohort(
    sessions: Sequence[AssaySessionSpec],
    *,
    title: str = "Annolid Assay Cohort Analysis",
    metrics: Optional[Sequence[str]] = None,
    seed: int = 42,
) -> AssayCohortReport:
    """Aggregate numeric assay endpoints across sessions and compute group comparisons."""
    session_rows: List[Dict[str, Any]] = []
    ordered_groups: List[str] = []
    all_metrics: List[str] = []
    seen_groups: set[str] = set()
    seen_metrics: set[str] = set()
    warnings_out: List[str] = []

    for spec in sessions:
        extracted: Dict[str, float] = {}
        if spec.source_path is not None:
            extracted.update(extract_metrics_from_assay_artifact(spec.source_path))
        extracted.update(
            {
                k: float(v)
                for k, v in spec.metrics.items()
                if _finite_float(v) is not None
            }
        )

        grp = str(spec.group or "ungrouped").strip()
        if grp not in seen_groups:
            seen_groups.add(grp)
            ordered_groups.append(grp)
        for mk in extracted:
            if mk not in seen_metrics:
                seen_metrics.add(mk)
                all_metrics.append(mk)

        row: Dict[str, Any] = {
            "session_id": spec.session_id,
            "subject_id": spec.subject_id or spec.session_id,
            "group": grp,
        }
        row.update(spec.metadata)
        row.update(extracted)
        session_rows.append(row)

    selected_metrics = (
        [m for m in metrics if m in seen_metrics] if metrics else list(all_metrics)
    )

    # Check subject/cage nesting warnings
    subj_counts = Counter((r["group"], r["subject_id"]) for r in session_rows)
    if any(c > 1 for c in subj_counts.values()):
        warnings_out.append(
            "Repeated observations detected for at least one subject_id within a group; "
            "consider averaging per subject or using a mixed-effects model."
        )
    cage_counts = Counter(
        (r["group"], r.get("cage")) for r in session_rows if r.get("cage")
    )
    if any(c > 1 for c in cage_counts.values()):
        warnings_out.append(
            "Multiple subjects share the same cage within a group (nested litter/cage design); "
            "verify cage-level sensitivity."
        )

    # Per-(group, metric) summaries
    by_metric_group: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    for row in session_rows:
        grp = str(row["group"])
        for mk in selected_metrics:
            val = _finite_float(row.get(mk))
            if val is not None:
                by_metric_group[(mk, grp)].append(val)

    group_summaries: List[AssayCohortGroupSummary] = []
    for mk in selected_metrics:
        for grp in ordered_groups:
            vals = by_metric_group.get((mk, grp), [])
            if not vals:
                continue
            arr = np.asarray(vals, dtype=np.float64)
            n = int(arr.size)
            sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
            sem = sd / math.sqrt(float(n)) if n > 1 else 0.0
            q25, med, q75 = [float(x) for x in np.percentile(arr, [25.0, 50.0, 75.0])]
            group_summaries.append(
                AssayCohortGroupSummary(
                    group=grp,
                    metric=mk,
                    n=n,
                    mean=float(np.mean(arr)),
                    sd=sd,
                    sem=sem,
                    median=med,
                    q25=q25,
                    q75=q75,
                )
            )

    raw_cmps: List[Dict[str, Any]] = []
    rng = np.random.default_rng(int(seed))
    for mk in selected_metrics:
        active_groups = [
            g for g in ordered_groups if len(by_metric_group.get((mk, g), ())) > 0
        ]
        if len(active_groups) < 2:
            continue
        group_arrays = [
            np.asarray(by_metric_group[(mk, g)], dtype=np.float64)
            for g in active_groups
        ]
        k = len(active_groups)
        if k == 2:
            param_name = "welch_t"
            p_stat, p_param = welch_t_test(group_arrays[0], group_arrays[1])
            nonparam_name = "mann_whitney_u"
            np_stat, p_nonparam = mann_whitney_u_exact(group_arrays[0], group_arrays[1])
            g_eff = float(_hedges_g(group_arrays[0], group_arrays[1]))
            d_eff = float(_cliffs_delta(group_arrays[0], group_arrays[1]))
            m_diff, ci_lo, ci_hi = _bootstrap_mean_diff_ci(
                group_arrays[0], group_arrays[1], n_boot=1000, rng=rng
            )
            tukey_rows: Tuple[Dict[str, Any], ...] = ()
            dunn_rows: Tuple[Dict[str, Any], ...] = ()
        else:
            param_name = "one_way_anova"
            p_stat, p_param = one_way_anova_exact(group_arrays)
            nonparam_name = "kruskal_wallis"
            np_stat, p_nonparam = kruskal_wallis_exact(group_arrays)
            g_eff = None
            d_eff = None
            m_diff = ci_lo = ci_hi = None
            tukey_rows = tuple(
                r.to_dict() for r in tukey_kramer_posthoc(group_arrays, active_groups)
            )
            dunn_rows = tuple(
                r.to_dict()
                for r in dunn_posthoc(group_arrays, active_groups, p_adjust="holm")
            )

        raw_cmps.append(
            {
                "metric": mk,
                "groups": tuple(active_groups),
                "parametric_test": param_name,
                "parametric_stat": float(p_stat),
                "p_parametric": max(0.0, min(1.0, float(p_param))),
                "nonparametric_test": nonparam_name,
                "nonparametric_stat": float(np_stat),
                "p_nonparametric": max(0.0, min(1.0, float(p_nonparam))),
                "hedges_g": g_eff,
                "cliffs_delta": d_eff,
                "mean_diff": m_diff,
                "mean_diff_ci95_low": ci_lo,
                "mean_diff_ci95_high": ci_hi,
                "tukey_posthoc": tukey_rows,
                "dunn_posthoc": dunn_rows,
            }
        )

    comparisons: List[AssayCohortComparison] = []
    if raw_cmps:
        q_p = benjamini_hochberg([r["p_parametric"] for r in raw_cmps])
        q_np = benjamini_hochberg([r["p_nonparametric"] for r in raw_cmps])
        for idx, r in enumerate(raw_cmps):
            comparisons.append(
                AssayCohortComparison(
                    metric=r["metric"],
                    groups=r["groups"],
                    parametric_test=r["parametric_test"],
                    parametric_stat=r["parametric_stat"],
                    p_parametric=r["p_parametric"],
                    q_parametric_bh=float(q_p[idx]),
                    nonparametric_test=r["nonparametric_test"],
                    nonparametric_stat=r["nonparametric_stat"],
                    p_nonparametric=r["p_nonparametric"],
                    q_nonparametric_bh=float(q_np[idx]),
                    hedges_g=r["hedges_g"],
                    cliffs_delta=r["cliffs_delta"],
                    mean_diff=r["mean_diff"],
                    mean_diff_ci95_low=r["mean_diff_ci95_low"],
                    mean_diff_ci95_high=r["mean_diff_ci95_high"],
                    tukey_posthoc=r["tukey_posthoc"],
                    dunn_posthoc=r["dunn_posthoc"],
                )
            )

    return AssayCohortReport(
        title=title,
        groups=tuple(ordered_groups),
        metrics=tuple(selected_metrics),
        session_rows=tuple(session_rows),
        group_summaries=tuple(group_summaries),
        comparisons=tuple(comparisons),
        warnings=tuple(warnings_out),
    )


def render_assay_cohort_markdown(report: AssayCohortReport) -> str:
    """Render a concise Markdown summary of the assay cohort statistics."""
    lines = [
        f"# {report.title}",
        "",
        f"- **Sessions:** {len(report.session_rows)}",
        f"- **Groups:** {', '.join(report.groups) if report.groups else 'none'}",
        f"- **Metrics:** {len(report.metrics)}",
        "",
    ]
    if report.warnings:
        lines.append("## Warnings")
        lines.append("")
        for w in report.warnings:
            lines.append(f"- {w}")
        lines.append("")

    if report.comparisons:
        lines.extend(
            [
                "## Group Comparisons",
                "",
                "| Metric | Groups | Parametric Test | p (param) | q (BH) | p (nonparam) | Hedges' g | Cliff's δ |",
                "| --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for c in report.comparisons:
            g_str = f"{c.hedges_g:.3f}" if c.hedges_g is not None else "—"
            d_str = f"{c.cliffs_delta:.3f}" if c.cliffs_delta is not None else "—"
            lines.append(
                f"| {c.metric} | {' vs '.join(c.groups)} | {c.parametric_test} | "
                f"{c.p_parametric:.4f} | {c.q_parametric_bh:.4f} | {c.p_nonparametric:.4f} | {g_str} | {d_str} |"
            )
        lines.append("")

    if report.group_summaries:
        lines.extend(
            [
                "## Group Summaries",
                "",
                "| Metric | Group | N | Mean | SEM | Median | IQR |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for s in report.group_summaries:
            lines.append(
                f"| {s.metric} | {s.group} | {s.n} | {s.mean:.3f} | {s.sem:.3f} | "
                f"{s.median:.3f} | [{s.q25:.3f}, {s.q75:.3f}] |"
            )
        lines.append("")
    return "\n".join(lines)


def _render_metric_bar_svg(
    metric: str,
    groups: Sequence[str],
    summaries: Mapping[str, AssayCohortGroupSummary],
    q_bh: Optional[float],
) -> str:
    width, height = 340, 200
    pad_l, pad_r, pad_t, pad_b = 52, 16, 36, 44
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    vals = [summaries[g].mean + summaries[g].sem for g in groups if g in summaries]
    max_v = max(max(vals, default=1.0) * 1.18, 1e-6)
    stars = ""
    if q_bh is not None:
        if q_bh < 0.001:
            stars = "***"
        elif q_bh < 0.01:
            stars = "**"
        elif q_bh < 0.05:
            stars = "*"
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        f'<rect width="{width}" height="{height}" fill="#ffffff" rx="6"/>',
        f'<text x="{width / 2:.1f}" y="20" text-anchor="middle" font-size="12" font-weight="600" fill="#0f172a">{html.escape(metric)}{(" " + stars) if stars else ""}</text>',
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" stroke="#475569" stroke-width="1"/>',
        f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{pad_l + plot_w}" y2="{pad_t + plot_h}" stroke="#475569" stroke-width="1"/>',
    ]
    n_g = max(1, len(groups))
    slot = plot_w / float(n_g)
    bar_w = max(14.0, min(52.0, slot * 0.6))
    for i, grp in enumerate(groups):
        s = summaries.get(grp)
        if s is None:
            continue
        cx = pad_l + (i + 0.5) * slot
        bx = cx - bar_w / 2.0
        bh = (max(0.0, s.mean) / max_v) * plot_h
        by = pad_t + plot_h - bh
        col = _GROUP_PALETTE[i % len(_GROUP_PALETTE)]
        parts.append(
            f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="3" fill="{col}" fill-opacity="0.88">'
            f"<title>{html.escape(grp)} — {html.escape(metric)}: {s.mean:.3f} ± {s.sem:.3f} (N={s.n})</title></rect>"
        )
        if s.sem > 1e-9:
            eh = (s.sem / max_v) * plot_h
            y0 = max(float(pad_t), by - eh)
            y1 = min(float(pad_t + plot_h), by + eh)
            parts.append(
                f'<line x1="{cx:.1f}" y1="{y0:.1f}" x2="{cx:.1f}" y2="{y1:.1f}" stroke="#0f172a" stroke-width="1.3"/>'
                f'<line x1="{cx - 4:.1f}" y1="{y0:.1f}" x2="{cx + 4:.1f}" y2="{y0:.1f}" stroke="#0f172a" stroke-width="1.3"/>'
                f'<line x1="{cx - 4:.1f}" y1="{y1:.1f}" x2="{cx + 4:.1f}" y2="{y1:.1f}" stroke="#0f172a" stroke-width="1.3"/>'
            )
        lbl = grp if len(grp) <= 12 else grp[:10] + "…"
        parts.append(
            f'<text x="{cx:.1f}" y="{pad_t + plot_h + 16}" text-anchor="middle" font-size="10.5" fill="#1e293b">{html.escape(lbl)}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def render_assay_cohort_html(report: AssayCohortReport) -> str:
    """Render a self-contained interactive offline HTML5 report (filter, sort, CSV export)."""
    by_metric: Dict[str, Dict[str, AssayCohortGroupSummary]] = defaultdict(dict)
    for gs in report.group_summaries:
        by_metric[gs.metric][gs.group] = gs
    q_by_metric = {c.metric: c.q_parametric_bh for c in report.comparisons}

    cards_html: List[str] = []
    for mk in report.metrics[:24]:
        q_val = q_by_metric.get(mk)
        sig_attr = "1" if (q_val is not None and q_val < 0.05) else "0"
        svg = _render_metric_bar_svg(mk, report.groups, by_metric.get(mk, {}), q_val)
        cards_html.append(
            f'<div class="chart-card" data-metric="{html.escape(mk.lower())}" data-sig="{sig_attr}">{svg}</div>'
        )

    cmp_rows_html: List[str] = []
    for c in report.comparisons:
        sig_attr = "1" if c.q_parametric_bh < 0.05 else "0"
        g_str = f"{c.hedges_g:.3f}" if c.hedges_g is not None else "—"
        d_str = f"{c.cliffs_delta:.3f}" if c.cliffs_delta is not None else "—"
        cmp_rows_html.append(
            f'<tr data-metric="{html.escape(c.metric.lower())}" data-sig="{sig_attr}">'
            f"<td>{html.escape(c.metric)}</td>"
            f"<td>{html.escape(' vs '.join(c.groups))}</td>"
            f"<td>{html.escape(c.parametric_test)}</td>"
            f"<td>{c.p_parametric:.4f}</td>"
            f"<td>{c.q_parametric_bh:.4f}</td>"
            f"<td>{c.p_nonparametric:.4f}</td>"
            f"<td>{g_str}</td>"
            f"<td>{d_str}</td>"
            "</tr>"
        )

    warnings_html = "".join(
        f'<div class="warn">{html.escape(w)}</div>' for w in report.warnings
    )
    safe_json = json.dumps(report.to_dict()).replace("</", "<\\/")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{html.escape(report.title)}</title>
<style>
:root {{ --bg:#f8fafc; --card:#fff; --fg:#0f172a; --muted:#475569; --border:#e2e8f0; --accent:#2563eb; }}
body {{ margin:0; padding:24px; background:var(--bg); color:var(--fg); font-family:system-ui,-apple-system,sans-serif; }}
.wrap {{ max-width:1200px; margin:0 auto; }}
.controls {{ display:flex; flex-wrap:wrap; gap:12px; align-items:center; margin:16px 0; }}
input[type=search] {{ padding:8px 12px; border:1px solid var(--border); border-radius:6px; min-width:260px; }}
button {{ padding:8px 14px; border:1px solid var(--accent); background:var(--accent); color:#fff; border-radius:6px; cursor:pointer; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(340px,1fr)); gap:16px; margin:16px 0; }}
.chart-card {{ background:var(--card); border:1px solid var(--border); border-radius:8px; padding:8px; }}
table {{ width:100%; border-collapse:collapse; background:var(--card); border:1px solid var(--border); }}
th, td {{ padding:8px 10px; border-bottom:1px solid var(--border); text-align:left; font-size:13px; }}
th {{ cursor:pointer; background:#f1f5f9; user-select:none; }}
.warn {{ background:#fef3c7; border:1px solid #f59e0b; padding:10px 12px; border-radius:6px; margin:8px 0; font-size:13px; }}
</style>
</head>
<body>
<div class="wrap">
<h1>{html.escape(report.title)}</h1>
<p style="color:var(--muted)">Sessions: {len(report.session_rows)} · Groups: {html.escape(", ".join(report.groups))} · Metrics: {len(report.metrics)}</p>
{warnings_html}
<div class="controls">
  <input id="metricFilter" type="search" placeholder="Filter metrics..." />
  <label><input id="sigOnly" type="checkbox" /> Significant only (BH-FDR q &lt; 0.05)</label>
  <button id="exportCsvBtn" type="button">Download Comparisons CSV</button>
</div>
<div class="grid" id="chartGrid">{"".join(cards_html)}</div>
<h2>Inferential Comparisons</h2>
<table id="cmpTable">
  <thead>
    <tr>
      <th data-col="0">Metric</th><th data-col="1">Groups</th><th data-col="2">Test</th>
      <th data-col="3">p (param)</th><th data-col="4">BH-FDR q</th><th data-col="5">p (nonparam)</th>
      <th data-col="6">Hedges' g</th><th data-col="7">Cliff's δ</th>
    </tr>
  </thead>
  <tbody>{"".join(cmp_rows_html)}</tbody>
</table>
</div>
<script id="annolidCohortData" type="application/json">{safe_json}</script>
<script>
(function() {{
  const filterInput = document.getElementById('metricFilter');
  const sigOnly = document.getElementById('sigOnly');
  const applyFilters = () => {{
    const q = (filterInput.value || '').trim().toLowerCase();
    const onlySig = !!sigOnly.checked;
    document.querySelectorAll('#chartGrid .chart-card, #cmpTable tbody tr').forEach((el) => {{
      const m = el.getAttribute('data-metric') || '';
      const s = el.getAttribute('data-sig') === '1';
      el.style.display = ((!q || m.includes(q)) && (!onlySig || s)) ? '' : 'none';
    }});
  }};
  filterInput.addEventListener('input', applyFilters);
  sigOnly.addEventListener('change', applyFilters);

  const table = document.getElementById('cmpTable');
  let sortDir = 1;
  table.querySelectorAll('th').forEach((th) => {{
    th.addEventListener('click', () => {{
      const idx = parseInt(th.getAttribute('data-col'), 10);
      sortDir = -sortDir;
      const tbody = table.querySelector('tbody');
      const rows = Array.from(tbody.querySelectorAll('tr'));
      rows.sort((a, b) => {{
        const av = a.children[idx].textContent.trim();
        const bv = b.children[idx].textContent.trim();
        const an = parseFloat(av), bn = parseFloat(bv);
        if (!Number.isNaN(an) && !Number.isNaN(bn)) return (an - bn) * sortDir;
        return av.localeCompare(bv) * sortDir;
      }});
      rows.forEach((r) => tbody.appendChild(r));
    }});
  }});

  document.getElementById('exportCsvBtn').addEventListener('click', () => {{
    const lines = [];
    table.querySelectorAll('tr').forEach((tr) => {{
      if (tr.style.display === 'none') return;
      const cells = Array.from(tr.children).map((c) => '"' + c.textContent.replace(/"/g, '""') + '"');
      lines.push(cells.join(','));
    }});
    const blob = new Blob([lines.join('\\n') + '\\n'], {{ type: 'text/csv;charset=utf-8' }});
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = 'assay_cohort_comparisons.csv';
    a.click();
    URL.revokeObjectURL(a.href);
  }});
}})();
</script>
</body>
</html>
"""


def write_assay_cohort_bundle(
    report: AssayCohortReport,
    output_dir: str | Path,
    *,
    prefix: str = "assay_cohort",
) -> Dict[str, str]:
    """Atomically write JSON, Markdown, interactive HTML5, and CSV summary artifacts."""
    out_root = Path(output_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    json_path = out_root / f"{prefix}_report.json"
    md_path = out_root / f"{prefix}_report.md"
    html_path = out_root / f"{prefix}_report.html"
    csv_path = out_root / f"{prefix}_comparisons.csv"

    atomic_write_json(json_path, report.to_dict(), indent=2)
    atomic_write_text(md_path, render_assay_cohort_markdown(report), encoding="utf-8")
    atomic_write_text(html_path, render_assay_cohort_html(report), encoding="utf-8")

    import io

    csv_buf = io.StringIO()
    writer = csv.writer(csv_buf)
    writer.writerow(
        [
            "metric",
            "groups",
            "parametric_test",
            "p_parametric",
            "q_parametric_bh",
            "nonparametric_test",
            "p_nonparametric",
            "q_nonparametric_bh",
            "hedges_g",
            "cliffs_delta",
        ]
    )
    for c in report.comparisons:
        writer.writerow(
            [
                c.metric,
                " vs ".join(c.groups),
                c.parametric_test,
                f"{c.p_parametric:.6f}",
                f"{c.q_parametric_bh:.6f}",
                c.nonparametric_test,
                f"{c.p_nonparametric:.6f}",
                f"{c.q_nonparametric_bh:.6f}",
                "" if c.hedges_g is None else f"{c.hedges_g:.6f}",
                "" if c.cliffs_delta is None else f"{c.cliffs_delta:.6f}",
            ]
        )
    atomic_write_text(csv_path, csv_buf.getvalue(), encoding="utf-8")
    return {
        "json": str(json_path),
        "markdown": str(md_path),
        "html": str(html_path),
        "comparisons_csv": str(csv_path),
    }
