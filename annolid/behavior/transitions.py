"""First-order Markov behavioral transition modeling and Graphviz/SVG rendering.

Provides group-wise and single-observation Markov transition matrix estimation
($N(i \\to j)$, $P(j \\mid i)$, target base rate, observed/expected lift),
BORIS square transition-grid building, CSV export, Graphviz DOT export, and
deterministic self-contained SVG flow-diagram rendering.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import io
import math
from pathlib import Path
import random
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from annolid.behavior.stats import _benjamini_hochberg
from annolid.behavior.time_budget import BehaviorInterval
from annolid.utils.atomic_io import atomic_write_text

__all__ = [
    "TransitionEdge",
    "TransitionSignificanceRow",
    "build_boris_transition_grid",
    "compute_observation_transition_permutations",
    "compute_observation_transitions",
    "compute_transition_matrix",
    "compute_transition_permutation_test",
    "export_transitions_graphviz_dot",
    "render_transitions_svg",
    "write_transition_matrix_csv",
    "write_transition_significance_csv",
    "write_transitions_graphviz_dot",
    "write_transitions_svg",
]


@dataclass(frozen=True)
class TransitionEdge:
    """First-order Markov transition edge ``from_behavior -> to_behavior``."""

    group: str
    from_behavior: str
    to_behavior: str
    count: int
    from_total: int
    probability: float
    target_base_rate: float
    lift: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "group": self.group,
            "from_behavior": self.from_behavior,
            "to_behavior": self.to_behavior,
            "count": int(self.count),
            "from_total": int(self.from_total),
            "probability": round(float(self.probability), 6),
            "target_base_rate": round(float(self.target_base_rate), 6),
            "lift": round(float(self.lift), 6),
        }


@dataclass(frozen=True)
class TransitionSignificanceRow:
    """Behatrix-style Monte Carlo permutation significance result for ``A -> B``."""

    group: str
    from_behavior: str
    to_behavior: str
    observed_count: int
    observed_probability: float
    expected_mean_count: float
    expected_sd_count: float
    z_score: float
    p_value_greater: float
    p_value_less: float
    p_value_two_sided: float
    q_value_bh: float
    significant: bool
    direction: str  # "enriched", "depleted", or "ns"
    n_permutations: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "group": self.group,
            "from_behavior": self.from_behavior,
            "to_behavior": self.to_behavior,
            "observed_count": int(self.observed_count),
            "observed_probability": round(float(self.observed_probability), 6),
            "expected_mean_count": round(float(self.expected_mean_count), 6),
            "expected_sd_count": round(float(self.expected_sd_count), 6),
            "z_score": round(float(self.z_score), 4),
            "p_value_greater": round(float(self.p_value_greater), 6),
            "p_value_less": round(float(self.p_value_less), 6),
            "p_value_two_sided": round(float(self.p_value_two_sided), 6),
            "q_value_bh": round(float(self.q_value_bh), 6),
            "significant": bool(self.significant),
            "direction": self.direction,
            "n_permutations": int(self.n_permutations),
        }


def compute_transition_matrix(
    sequences_by_group: Mapping[str, Sequence[Sequence[BehaviorInterval]]],
    *,
    max_transition_gap_s: Optional[float] = None,
    include_self_transitions: bool = True,
) -> Tuple[TransitionEdge, ...]:
    """Compute first-order Markov transition probabilities per group and pooled ``__all__``."""

    def _edges_for_group(
        group_name: str, sequences: Sequence[Sequence[BehaviorInterval]]
    ) -> List[TransitionEdge]:
        pair_counts: Counter[Tuple[str, str]] = Counter()
        from_totals: Counter[str] = Counter()
        target_totals: Counter[str] = Counter()
        grand_total = 0

        for seq in sequences:
            ordered = sorted(seq, key=lambda iv: (iv.start, iv.end, iv.behavior))
            for prev_iv, next_iv in zip(ordered, ordered[1:]):
                if (
                    not include_self_transitions
                    and prev_iv.behavior == next_iv.behavior
                ):
                    continue
                gap = next_iv.start - prev_iv.end
                if max_transition_gap_s is not None and gap > float(
                    max_transition_gap_s
                ):
                    continue
                pair_counts[(prev_iv.behavior, next_iv.behavior)] += 1
                from_totals[prev_iv.behavior] += 1
                target_totals[next_iv.behavior] += 1
                grand_total += 1

        if grand_total == 0:
            return []

        edges: List[TransitionEdge] = []
        for (src, dst), count in sorted(
            pair_counts.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1])
        ):
            denom = from_totals[src]
            prob = count / float(denom) if denom > 0 else 0.0
            base_rate = target_totals[dst] / float(grand_total)
            lift = (prob / base_rate) if base_rate > 0 else 0.0
            edges.append(
                TransitionEdge(
                    group=group_name,
                    from_behavior=src,
                    to_behavior=dst,
                    count=int(count),
                    from_total=int(denom),
                    probability=prob,
                    target_base_rate=base_rate,
                    lift=lift,
                )
            )
        return edges

    all_edges: List[TransitionEdge] = []
    pooled_sequences: List[Sequence[BehaviorInterval]] = []
    for grp in sorted(sequences_by_group):
        seqs = list(sequences_by_group[grp])
        pooled_sequences.extend(seqs)
        all_edges.extend(_edges_for_group(grp, seqs))

    if len(sequences_by_group) > 1 and pooled_sequences:
        all_edges.extend(_edges_for_group("__all__", pooled_sequences))

    return tuple(all_edges)


def write_transition_matrix_csv(
    edges: Iterable[TransitionEdge], output_path: Path | str
) -> Path:
    """Atomically write behavioral Markov transition matrix edges to CSV."""
    dst = Path(output_path)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "Group",
            "FromBehavior",
            "ToBehavior",
            "Count",
            "FromTotal",
            "Probability",
            "TargetBaseRate",
            "Lift",
        ]
    )
    for e in edges:
        writer.writerow(
            [
                e.group,
                e.from_behavior,
                e.to_behavior,
                e.count,
                e.from_total,
                f"{e.probability:.6f}",
                f"{e.target_base_rate:.6f}",
                f"{e.lift:.6f}",
            ]
        )
    atomic_write_text(dst, buf.getvalue(), encoding="utf-8")
    return dst


def compute_observation_transitions(
    intervals: Iterable[BehaviorInterval],
    *,
    group_name: str = "session",
    max_transition_gap_s: Optional[float] = None,
    include_self_transitions: bool = True,
) -> Tuple[TransitionEdge, ...]:
    """Compute per-subject sequential Markov transitions for a single observation."""
    by_subj: Dict[str, List[BehaviorInterval]] = defaultdict(list)
    for iv in intervals:
        by_subj[iv.subject].append(iv)
    if not by_subj:
        return ()
    return compute_transition_matrix(
        {group_name: list(by_subj.values())},
        max_transition_gap_s=max_transition_gap_s,
        include_self_transitions=include_self_transitions,
    )


def compute_transition_permutation_test(
    sequences_by_group: Mapping[str, Sequence[Sequence[BehaviorInterval]]],
    *,
    n_permutations: int = 1000,
    seed: int = 42,
    max_transition_gap_s: Optional[float] = None,
    include_self_transitions: bool = True,
    include_zero_count_pairs: bool = False,
    alpha: float = 0.05,
) -> Tuple[TransitionSignificanceRow, ...]:
    """Run Behatrix-style Monte Carlo sequence permutation tests per group.

    Shuffles behavior token order within each contiguous sequence chain ``n_permutations``
    times (preserving marginal behavior counts and chain boundaries) to test whether each
    observed transition ``A -> B`` occurs significantly more (``enriched``) or less
    (``depleted``) frequently than expected by chance.
    """
    n_perm = int(n_permutations)
    if n_perm <= 0:
        return ()
    alpha_f = max(0.0, min(1.0, float(alpha)))
    rng = random.Random(int(seed))

    def _split_chains(
        sequences: Sequence[Sequence[BehaviorInterval]],
    ) -> List[List[str]]:
        chains: List[List[str]] = []
        for seq in sequences:
            ordered = sorted(seq, key=lambda iv: (iv.start, iv.end, iv.behavior))
            if len(ordered) < 2:
                continue
            cur_chain: List[str] = [ordered[0].behavior]
            for prev_iv, next_iv in zip(ordered, ordered[1:]):
                gap = next_iv.start - prev_iv.end
                if max_transition_gap_s is not None and gap > float(
                    max_transition_gap_s
                ):
                    if len(cur_chain) >= 2:
                        chains.append(cur_chain)
                    cur_chain = [next_iv.behavior]
                else:
                    cur_chain.append(next_iv.behavior)
            if len(cur_chain) >= 2:
                chains.append(cur_chain)
        return chains

    def _test_group(
        group_name: str, sequences: Sequence[Sequence[BehaviorInterval]]
    ) -> List[TransitionSignificanceRow]:
        chains_str = _split_chains(sequences)
        if not chains_str:
            return []

        vocab = sorted({b for ch in chains_str for b in ch})
        tok_id = {b: idx for idx, b in enumerate(vocab)}
        k = len(vocab)
        chains_int = [[tok_id[b] for b in ch] for ch in chains_str]

        obs_counts: Counter[int] = Counter()
        from_totals: Counter[int] = Counter()
        to_totals: Counter[int] = Counter()
        for ch in chains_int:
            for a, b in zip(ch, ch[1:]):
                if not include_self_transitions and a == b:
                    continue
                obs_counts[a * k + b] += 1
                from_totals[a] += 1
                to_totals[b] += 1

        if not obs_counts:
            return []

        if include_zero_count_pairs:
            # Include all feasible (from, to) pairs with non-zero marginals so
            # mutually inhibited (observed_count == 0) pairs are tested and
            # BH-FDR family size m covers the full feasible transition table.
            tracked_keys = sorted(
                a * k + b
                for a in from_totals
                for b in to_totals
                if include_self_transitions or a != b
            )
        else:
            tracked_keys = sorted(obs_counts.keys())
        sim_sum: Dict[int, float] = {key: 0.0 for key in tracked_keys}
        sim_sq_sum: Dict[int, float] = {key: 0.0 for key in tracked_keys}
        ge_counts: Dict[int, int] = {key: 0 for key in tracked_keys}
        le_counts: Dict[int, int] = {key: 0 for key in tracked_keys}

        if include_self_transitions:
            work_chains = [list(ch) for ch in chains_int]
            for _ in range(n_perm):
                perm_tally: Counter[int] = Counter()
                for ch in work_chains:
                    rng.shuffle(ch)
                    for a, b in zip(ch, ch[1:]):
                        perm_tally[a * k + b] += 1
                for key in tracked_keys:
                    c_sim = perm_tally.get(key, 0)
                    c_obs = obs_counts[key]
                    sim_sum[key] += float(c_sim)
                    sim_sq_sum[key] += float(c_sim * c_sim)
                    if c_sim >= c_obs:
                        ge_counts[key] += 1
                    if c_sim <= c_obs:
                        le_counts[key] += 1
        else:
            # Structural-zero-diagonal null: preserve exact observed non-self
            # transition count, row out-degrees, and column in-degrees by sampling
            # uniformly over valid zero-diagonal edge pairings (src[m] != dst[m])
            # using a symmetric 2-swap + 3-cycle Markov chain.
            src_edges: List[int] = []
            dst_edges: List[int] = []
            for ch in chains_int:
                for a, b in zip(ch, ch[1:]):
                    if a != b:
                        src_edges.append(a)
                        dst_edges.append(b)
            n_edges = len(src_edges)
            if k <= 2 or n_edges < 2:
                # For <= 2 states (or < 2 edges), structural zero diagonal + fixed
                # marginals uniquely determines the transition table.
                for key in tracked_keys:
                    c_obs = obs_counts[key]
                    sim_sum[key] = float(n_perm * c_obs)
                    sim_sq_sum[key] = float(n_perm * c_obs * c_obs)
                    ge_counts[key] = n_perm
                    le_counts[key] = n_perm
            else:
                cur_counts = [0] * (k * k)
                for a, b in zip(src_edges, dst_edges):
                    cur_counts[a * k + b] += 1

                def _step_zero_diag(n_steps: int) -> None:
                    randrange = rng.randrange
                    rand_f = rng.random
                    for _ in range(n_steps):
                        if n_edges >= 3 and rand_f() < 0.2:
                            i = randrange(n_edges)
                            j = randrange(n_edges - 1)
                            if j >= i:
                                j += 1
                            l_idx = randrange(n_edges - 2)
                            lo, hi = (i, j) if i < j else (j, i)
                            if l_idx >= lo:
                                l_idx += 1
                            if l_idx >= hi:
                                l_idx += 1
                            si, sj, sl = (
                                src_edges[i],
                                src_edges[j],
                                src_edges[l_idx],
                            )
                            di, dj, dl = (
                                dst_edges[i],
                                dst_edges[j],
                                dst_edges[l_idx],
                            )
                            if si != dl and sj != di and sl != dj:
                                cur_counts[si * k + di] -= 1
                                cur_counts[sj * k + dj] -= 1
                                cur_counts[sl * k + dl] -= 1
                                dst_edges[i] = dl
                                dst_edges[j] = di
                                dst_edges[l_idx] = dj
                                cur_counts[si * k + dl] += 1
                                cur_counts[sj * k + di] += 1
                                cur_counts[sl * k + dj] += 1
                        else:
                            i = randrange(n_edges)
                            j = randrange(n_edges - 1)
                            if j >= i:
                                j += 1
                            si, sj = src_edges[i], src_edges[j]
                            di, dj = dst_edges[i], dst_edges[j]
                            if si != dj and sj != di:
                                if si != sj and di != dj:
                                    cur_counts[si * k + di] -= 1
                                    cur_counts[sj * k + dj] -= 1
                                    cur_counts[si * k + dj] += 1
                                    cur_counts[sj * k + di] += 1
                                dst_edges[i] = dj
                                dst_edges[j] = di

                burn_in = max(64, min(20000, int(2 * n_edges * math.log(n_edges + 2))))
                steps_per_sample = max(32, min(4000, 2 * n_edges))
                _step_zero_diag(burn_in)
                for _ in range(n_perm):
                    _step_zero_diag(steps_per_sample)
                    for key in tracked_keys:
                        c_sim = cur_counts[key]
                        c_obs = obs_counts[key]
                        sim_sum[key] += float(c_sim)
                        sim_sq_sum[key] += float(c_sim * c_sim)
                        if c_sim >= c_obs:
                            ge_counts[key] += 1
                        if c_sim <= c_obs:
                            le_counts[key] += 1

        raw_stats: List[
            Tuple[int, int, int, float, float, float, float, float, float, float]
        ] = []
        p_two_list: List[float] = []
        denom_perm = float(n_perm + 1)
        for key in tracked_keys:
            a = key // k
            b = key % k
            c_obs = int(obs_counts[key])
            f_tot = from_totals[a]
            obs_prob = (float(c_obs) / float(f_tot)) if f_tot > 0 else 0.0
            exp_mean = sim_sum[key] / float(n_perm)
            var = max(0.0, (sim_sq_sum[key] / float(n_perm)) - exp_mean * exp_mean)
            exp_sd = math.sqrt(var)
            z_val = (float(c_obs) - exp_mean) / exp_sd if exp_sd > 1e-12 else 0.0
            p_gt = (ge_counts[key] + 1) / denom_perm
            p_lt = (le_counts[key] + 1) / denom_perm
            p_two = min(1.0, 2.0 * min(p_gt, p_lt))
            p_two_list.append(p_two)
            raw_stats.append(
                (a, b, c_obs, obs_prob, exp_mean, exp_sd, z_val, p_gt, p_lt, p_two)
            )

        q_vals = _benjamini_hochberg(p_two_list)
        out_rows: List[TransitionSignificanceRow] = []
        for stat, q_val in zip(raw_stats, q_vals):
            a, b, c_obs, obs_prob, exp_mean, exp_sd, z_val, p_gt, p_lt, p_two = stat
            q_num = float(q_val) if q_val is not None else p_two
            is_sig = bool(q_num < alpha_f)
            if is_sig and float(c_obs) > exp_mean:
                direction = "enriched"
            elif is_sig and float(c_obs) < exp_mean:
                direction = "depleted"
            else:
                direction = "ns"
            out_rows.append(
                TransitionSignificanceRow(
                    group=group_name,
                    from_behavior=vocab[a],
                    to_behavior=vocab[b],
                    observed_count=c_obs,
                    observed_probability=obs_prob,
                    expected_mean_count=exp_mean,
                    expected_sd_count=exp_sd,
                    z_score=z_val,
                    p_value_greater=p_gt,
                    p_value_less=p_lt,
                    p_value_two_sided=p_two,
                    q_value_bh=q_num,
                    significant=is_sig,
                    direction=direction,
                    n_permutations=n_perm,
                )
            )
        out_rows.sort(
            key=lambda r: (
                r.p_value_two_sided,
                -r.observed_count,
                r.from_behavior,
                r.to_behavior,
            )
        )
        return out_rows

    all_rows: List[TransitionSignificanceRow] = []
    pooled: List[Sequence[BehaviorInterval]] = []
    for grp in sorted(sequences_by_group):
        seqs = list(sequences_by_group[grp])
        pooled.extend(seqs)
        all_rows.extend(_test_group(grp, seqs))
    if len(sequences_by_group) > 1 and pooled:
        all_rows.extend(_test_group("__all__", pooled))
    return tuple(all_rows)


def compute_observation_transition_permutations(
    intervals: Iterable[BehaviorInterval],
    *,
    group_name: str = "session",
    n_permutations: int = 1000,
    seed: int = 42,
    max_transition_gap_s: Optional[float] = None,
    include_self_transitions: bool = True,
    include_zero_count_pairs: bool = False,
    alpha: float = 0.05,
) -> Tuple[TransitionSignificanceRow, ...]:
    """Run Behatrix-style transition permutation test for a single observation."""
    by_subj: Dict[str, List[BehaviorInterval]] = defaultdict(list)
    for iv in intervals:
        by_subj[iv.subject].append(iv)
    if not by_subj:
        return ()
    return compute_transition_permutation_test(
        {group_name: list(by_subj.values())},
        n_permutations=n_permutations,
        seed=seed,
        max_transition_gap_s=max_transition_gap_s,
        include_self_transitions=include_self_transitions,
        include_zero_count_pairs=include_zero_count_pairs,
        alpha=alpha,
    )


def write_transition_significance_csv(
    rows: Iterable[TransitionSignificanceRow], output_path: Path | str
) -> Path:
    """Atomically write Behatrix-style transition permutation significance rows to CSV."""
    dst = Path(output_path)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "Group",
            "FromBehavior",
            "ToBehavior",
            "ObservedCount",
            "ObservedProbability",
            "ExpectedMeanCount",
            "ExpectedSDCount",
            "ZScore",
            "PValueGreater",
            "PValueLess",
            "PValueTwoSided",
            "QValueBH",
            "Significant",
            "Direction",
            "Permutations",
        ]
    )
    for r in rows:
        writer.writerow(
            [
                r.group,
                r.from_behavior,
                r.to_behavior,
                r.observed_count,
                f"{r.observed_probability:.6f}",
                f"{r.expected_mean_count:.6f}",
                f"{r.expected_sd_count:.6f}",
                f"{r.z_score:.4f}",
                f"{r.p_value_greater:.6f}",
                f"{r.p_value_less:.6f}",
                f"{r.p_value_two_sided:.6f}",
                f"{r.q_value_bh:.6f}",
                "true" if r.significant else "false",
                r.direction,
                r.n_permutations,
            ]
        )
    atomic_write_text(dst, buf.getvalue(), encoding="utf-8")
    return dst


def build_boris_transition_grid(
    edges: Iterable[TransitionEdge],
    *,
    group: Optional[str] = None,
    mode: str = "probability",
) -> Tuple[List[str], List[List[float]]]:
    """Build a square BORIS transition matrix ``(behaviors, grid)``.

    Args:
        edges: TransitionEdge sequence.
        group: Optional group filter (defaults to ``"__all__"`` if present, else first group).
        mode: One of:
            - ``"probability"``: row-normalized $P(j \\mid i)$ (frequencies after each behavior)
            - ``"count"``: raw number of transitions $N(i \\to j)$
            - ``"total_frequency"``: fraction of all transitions $N(i \\to j) / \\sum N$
    """
    edge_list = list(edges)
    if not edge_list:
        return [], []
    groups_present = {e.group for e in edge_list}
    target_group = (
        group
        if group is not None
        else ("__all__" if "__all__" in groups_present else sorted(groups_present)[0])
    )
    filtered = [e for e in edge_list if e.group == target_group]
    if not filtered:
        return [], []

    behaviors = sorted(
        {e.from_behavior for e in filtered} | {e.to_behavior for e in filtered}
    )
    idx_map = {b: i for i, b in enumerate(behaviors)}
    n = len(behaviors)
    grid = [[0.0 for _ in range(n)] for _ in range(n)]
    grand_total = sum(e.count for e in filtered)

    norm_mode = str(mode or "probability").strip().lower()
    if norm_mode not in {"probability", "count", "total_frequency"}:
        raise ValueError(
            f"Unsupported transition matrix mode '{mode}'. Choose probability, count, or total_frequency."
        )

    for e in filtered:
        r = idx_map[e.from_behavior]
        c = idx_map[e.to_behavior]
        if norm_mode == "count":
            grid[r][c] = float(e.count)
        elif norm_mode == "total_frequency":
            grid[r][c] = (
                (float(e.count) / float(grand_total)) if grand_total > 0 else 0.0
            )
        else:
            grid[r][c] = float(e.probability)

    return behaviors, grid


def _escape_dot(text: str) -> str:
    return (
        str(text)
        .replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\r", "\\r")
        .replace("\n", "\\n")
    )


def _sig_stars(p_val: Optional[float]) -> str:
    if p_val is None:
        return ""
    if p_val < 0.001:
        return "***"
    if p_val < 0.01:
        return "**"
    if p_val < 0.05:
        return "*"
    return ""


def _build_significance_lookup(
    significance_rows: Optional[Iterable[TransitionSignificanceRow]],
    target_group: str,
) -> Dict[Tuple[str, str], TransitionSignificanceRow]:
    if significance_rows is None:
        return {}
    exact: Dict[Tuple[str, str], TransitionSignificanceRow] = {}
    fallback: Dict[Tuple[str, str], TransitionSignificanceRow] = {}
    for row in significance_rows:
        pair = (row.from_behavior, row.to_behavior)
        if row.group == target_group:
            exact[pair] = row
        elif pair not in fallback:
            fallback[pair] = row
    return exact or fallback


def export_transitions_graphviz_dot(
    edges: Iterable[TransitionEdge],
    *,
    group: Optional[str] = None,
    min_probability: float = 0.01,
    min_count: int = 1,
    title: Optional[str] = None,
    significance_rows: Optional[Iterable[TransitionSignificanceRow]] = None,
    only_significant: bool = False,
) -> str:
    """Export behavioral transitions as a BORIS/Behatrix-compatible Graphviz DOT script."""
    edge_list = list(edges)
    groups_present = {e.group for e in edge_list}
    target_group = (
        group
        if group is not None
        else (
            "__all__"
            if "__all__" in groups_present
            else (sorted(groups_present)[0] if groups_present else "session")
        )
    )
    sig_lookup = _build_significance_lookup(significance_rows, target_group)
    filtered = [
        e
        for e in edge_list
        if e.group == target_group
        and e.count >= max(1, int(min_count))
        and e.probability >= float(min_probability)
        and (
            not only_significant
            or not sig_lookup
            or (
                (e.from_behavior, e.to_behavior) in sig_lookup
                and sig_lookup[(e.from_behavior, e.to_behavior)].significant
            )
        )
    ]

    lines = [
        "digraph BehavioralTransitions {",
        "  rankdir=LR;",
        '  node [shape=box, style="rounded,filled", fillcolor="#EEF4FB", color="#3B6EA5", fontname="Helvetica"];',
        '  edge [fontname="Helvetica", fontsize=10];',
    ]
    graph_title = title or f"Behavioral Transitions ({target_group})"
    lines.append(f'  labelloc="t"; label="{_escape_dot(graph_title)}";')

    nodes = sorted(
        {e.from_behavior for e in filtered} | {e.to_behavior for e in filtered}
    )
    for node in nodes:
        lines.append(f'  "{_escape_dot(node)}";')

    for e in filtered:
        pen = 1.0 + 4.0 * max(0.0, min(1.0, float(e.probability)))
        sig = sig_lookup.get((e.from_behavior, e.to_behavior))
        stars = (
            _sig_stars(sig.q_value_bh) if (sig is not None and sig.significant) else ""
        )
        lbl = f"{e.probability:.2f}{stars} (n={e.count})"
        extra = ""
        if sig is not None:
            if sig.direction == "enriched":
                extra = ', color="#1d4ed8", fontcolor="#1d4ed8"'
            elif sig.direction == "depleted":
                extra = ', color="#d97706", fontcolor="#b45309", style="dashed"'
            else:
                extra = ', color="#94a3b8", fontcolor="#64748b"'
        lines.append(
            f'  "{_escape_dot(e.from_behavior)}" -> "{_escape_dot(e.to_behavior)}" '
            f'[label="{lbl}", penwidth={pen:.2f}{extra}];'
        )
    lines.append("}")
    return "\n".join(lines) + "\n"


def write_transitions_graphviz_dot(
    edges: Iterable[TransitionEdge],
    output_path: Path | str,
    *,
    group: Optional[str] = None,
    min_probability: float = 0.01,
    min_count: int = 1,
    title: Optional[str] = None,
    significance_rows: Optional[Iterable[TransitionSignificanceRow]] = None,
    only_significant: bool = False,
) -> Path:
    dst = Path(output_path)
    dot_text = export_transitions_graphviz_dot(
        edges,
        group=group,
        min_probability=min_probability,
        min_count=min_count,
        title=title,
        significance_rows=significance_rows,
        only_significant=only_significant,
    )
    atomic_write_text(dst, dot_text, encoding="utf-8")
    return dst


def _xml_escape(text: object) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def render_transitions_svg(
    edges: Iterable[TransitionEdge],
    *,
    group: Optional[str] = None,
    min_probability: float = 0.05,
    min_count: int = 1,
    title: str = "Behavioral Transition Diagram",
    width: int = 720,
    height: int = 560,
    significance_rows: Optional[Iterable[TransitionSignificanceRow]] = None,
    only_significant: bool = False,
) -> str:
    """Render a deterministic, self-contained SVG flow diagram of behavioral transitions."""
    edge_list = list(edges)
    groups_present = {e.group for e in edge_list}
    target_group = (
        group
        if group is not None
        else (
            "__all__"
            if "__all__" in groups_present
            else (sorted(groups_present)[0] if groups_present else "session")
        )
    )
    sig_lookup = _build_significance_lookup(significance_rows, target_group)
    filtered = [
        e
        for e in edge_list
        if e.group == target_group
        and e.count >= max(1, int(min_count))
        and e.probability >= float(min_probability)
        and (
            not only_significant
            or not sig_lookup
            or (
                (e.from_behavior, e.to_behavior) in sig_lookup
                and sig_lookup[(e.from_behavior, e.to_behavior)].significant
            )
        )
    ]
    nodes = sorted(
        {e.from_behavior for e in filtered} | {e.to_behavior for e in filtered}
    )

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        "<defs>",
        '  <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">',
        '    <path d="M 0 1 L 10 5 L 0 9 z" fill="#334155"/>',
        "  </marker>",
        '  <marker id="arrow-enriched" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">',
        '    <path d="M 0 1 L 10 5 L 0 9 z" fill="#1d4ed8"/>',
        "  </marker>",
        '  <marker id="arrow-depleted" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">',
        '    <path d="M 0 1 L 10 5 L 0 9 z" fill="#d97706"/>',
        "  </marker>",
        '  <marker id="arrow-ns" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">',
        '    <path d="M 0 1 L 10 5 L 0 9 z" fill="#94a3b8"/>',
        "  </marker>",
        "</defs>",
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{width / 2:.1f}" y="30" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="16" font-weight="bold" fill="#0f172a">{_xml_escape(title)} ({_xml_escape(target_group)})</text>',
    ]

    if not nodes:
        parts.append(
            f'<text x="{width / 2:.1f}" y="{height / 2:.1f}" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="13" fill="#64748b">No transitions meet threshold.</text>'
        )
        parts.append("</svg>")
        return "\n".join(parts)

    cx = width / 2.0
    cy = (height + 24.0) / 2.0
    radius = min(width, height - 76) * 0.34 if len(nodes) > 1 else 0.0
    node_r = 34.0
    coords: Dict[str, Tuple[float, float]] = {}
    for idx, node in enumerate(nodes):
        angle = -math.pi / 2.0 + (2.0 * math.pi * idx) / max(1, len(nodes))
        coords[node] = (cx + radius * math.cos(angle), cy + radius * math.sin(angle))

    for e in filtered:
        x1, y1 = coords[e.from_behavior]
        x2, y2 = coords[e.to_behavior]
        stroke_w = 1.2 + 4.2 * max(0.0, min(1.0, float(e.probability)))
        sig = sig_lookup.get((e.from_behavior, e.to_behavior))
        stars = (
            _sig_stars(sig.q_value_bh) if (sig is not None and sig.significant) else ""
        )
        stroke_col = "#334155"
        text_col = "#0f172a"
        marker_ref = "url(#arrow)"
        dash_attr = ""
        stroke_op = "0.82"
        if sig is not None:
            if sig.direction == "enriched":
                stroke_col = "#1d4ed8"
                text_col = "#1d4ed8"
                marker_ref = "url(#arrow-enriched)"
                stroke_op = "0.95"
            elif sig.direction == "depleted":
                stroke_col = "#d97706"
                text_col = "#b45309"
                marker_ref = "url(#arrow-depleted)"
                dash_attr = ' stroke-dasharray="5,3"'
                stroke_op = "0.85"
            else:
                stroke_col = "#94a3b8"
                text_col = "#64748b"
                marker_ref = "url(#arrow-ns)"
                stroke_op = "0.55"

        edge_lbl = f"{e.probability:.2f}{stars}"
        tip = (
            f"{e.from_behavior} -> {e.to_behavior}: p={e.probability:.3f}, n={e.count}"
            + (
                f", perm p={sig.p_value_two_sided:.4f} (z={sig.z_score:.2f}, {sig.direction})"
                if sig is not None
                else ""
            )
        )

        if e.from_behavior == e.to_behavior:
            lx = x1
            ly = y1 - node_r - 22.0
            parts.append(
                f'<path d="M {x1 - 14:.1f} {y1 - node_r + 4:.1f} C {x1 - 36:.1f} {ly - 20:.1f}, {x1 + 36:.1f} {ly - 20:.1f}, {x1 + 14:.1f} {y1 - node_r + 4:.1f}" '
                f'fill="none" stroke="{stroke_col}" stroke-opacity="{stroke_op}" stroke-width="{stroke_w:.2f}"{dash_attr} marker-end="{marker_ref}">'
                f"<title>{_xml_escape(tip)}</title></path>"
            )
            parts.append(
                f'<text x="{lx:.1f}" y="{ly - 14:.1f}" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="10" font-weight="600" fill="{text_col}">{_xml_escape(edge_lbl)}</text>'
            )
            continue

        dx = x2 - x1
        dy = y2 - y1
        dist = max(1e-6, math.hypot(dx, dy))
        ux = dx / dist
        uy = dy / dist
        nx = -uy * 16.0
        ny = ux * 16.0
        sx = x1 + ux * node_r + nx * 0.35
        sy = y1 + uy * node_r + ny * 0.35
        ex = x2 - ux * (node_r + 4.0) + nx * 0.35
        ey = y2 - uy * (node_r + 4.0) + ny * 0.35
        qx = 0.5 * (x1 + x2) + nx
        qy = 0.5 * (y1 + y2) + ny
        parts.append(
            f'<path d="M {sx:.1f} {sy:.1f} Q {qx:.1f} {qy:.1f} {ex:.1f} {ey:.1f}" '
            f'fill="none" stroke="{stroke_col}" stroke-opacity="{stroke_op}" stroke-width="{stroke_w:.2f}"{dash_attr} marker-end="{marker_ref}">'
            f"<title>{_xml_escape(tip)}</title></path>"
        )
        lx = 0.25 * sx + 0.5 * qx + 0.25 * ex
        ly = 0.25 * sy + 0.5 * qy + 0.25 * ey
        parts.append(
            f'<text x="{lx:.1f}" y="{ly - 3:.1f}" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="10" font-weight="600" fill="{text_col}">{_xml_escape(edge_lbl)}</text>'
        )

    palette = (
        "#dbeafe",
        "#dcfce7",
        "#fef3c7",
        "#f3e8ff",
        "#ffe4e6",
        "#cffafe",
        "#e2e8f0",
    )
    for idx, node in enumerate(nodes):
        nx_pos, ny_pos = coords[node]
        fill_c = palette[idx % len(palette)]
        label = node if len(node) <= 14 else node[:12] + "…"
        parts.append(
            f'<circle cx="{nx_pos:.1f}" cy="{ny_pos:.1f}" r="{node_r:.1f}" fill="{fill_c}" stroke="#1e3a8a" stroke-width="1.6"/>'
        )
        parts.append(
            f'<text x="{nx_pos:.1f}" y="{ny_pos + 4:.1f}" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="11" font-weight="600" fill="#0f172a">{_xml_escape(label)}</text>'
        )

    if sig_lookup:
        parts.append(
            f'<text x="{width / 2:.1f}" y="{height - 10}" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="10" fill="#475569">'
            "Permutation significance: blue solid = enriched (* p&lt;0.05, ** p&lt;0.01, *** p&lt;0.001) · amber dashed = depleted · gray = n.s."
            "</text>"
        )

    parts.append("</svg>")
    return "\n".join(parts)


def write_transitions_svg(
    edges: Iterable[TransitionEdge],
    output_path: Path | str,
    **kwargs: Any,
) -> Path:
    dst = Path(output_path)
    svg_text = render_transitions_svg(edges, **kwargs)
    atomic_write_text(dst, svg_text, encoding="utf-8")
    return dst
