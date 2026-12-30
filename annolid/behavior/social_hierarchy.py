"""Social hierarchy, dominance rating (Elo, David's Score, Landau's h', steepness, transitivity),
multi-assay rank stability, confound audits, and pose-derived dominance primitives.

Pure Python + NumPy + standalone SVG implementation (zero eager ``matplotlib`` or
``scipy`` dependencies) supporting group-housed ethology and multi-paradigm behavioral
neuroscience assays (Food Pellet Competition Test, Tube Test, Warm Spot Test, chase,
displacement, push, retreat, attack, submission, and win-loss matrices).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import io
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from annolid.behavior.stats import (
    binomial_test_exact,
    kendall_tau_b,
    kendall_w,
    paired_t_test,
    spearman_rho,
    wilcoxon_signed_rank_exact,
)
from annolid.utils.atomic_io import atomic_write_json, atomic_write_text

__all__ = [
    "SocialHierarchyError",
    "DirectedInteraction",
    "IndividualDominanceRow",
    "SocialHierarchyReport",
    "AssayPairwiseStabilityRow",
    "SubjectRankStabilityRow",
    "MultiAssayHierarchyStabilityReport",
    "CompetitionConfoundAudit",
    "load_interactions_csv",
    "load_assay_rankings_csv",
    "extract_directed_social_interactions_from_tracking",
    "extract_directed_social_interactions_from_pose",
    "analyze_social_hierarchy",
    "analyze_multi_assay_hierarchy_stability",
    "audit_competition_confounds",
    "render_elo_trajectories_svg",
    "render_dominance_network_svg",
    "render_rank_stability_heatmap_svg",
    "write_social_hierarchy_report",
]

_DEFAULT_PALETTE: Tuple[str, ...] = (
    "#2563eb",
    "#dc2626",
    "#059669",
    "#d97706",
    "#7c3aed",
    "#0891b2",
    "#db2777",
    "#4f46e5",
)


class SocialHierarchyError(ValueError):
    """Raised when directed social interaction data are empty or invalid."""


@dataclass(frozen=True)
class DirectedInteraction:
    """Single directed agonistic/dominance event from *winner* (actor) toward *loser* (recipient)."""

    winner: str
    loser: str
    timestamp_s: float = 0.0
    behavior: str = "dominance"
    weight: float = 1.0


@dataclass(frozen=True)
class IndividualDominanceRow:
    """Per-animal dominance rank, Elo score, David's Score, and network centrality."""

    subject: str
    rank: int
    wins: int
    losses: int
    win_rate: float
    elo_rating: float
    davids_score: float
    norm_davids_score: float
    out_degree: int
    in_degree: int
    weighted_out: float
    weighted_in: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "subject": self.subject,
            "rank": int(self.rank),
            "wins": int(self.wins),
            "losses": int(self.losses),
            "win_rate": round(float(self.win_rate), 6),
            "elo_rating": round(float(self.elo_rating), 3),
            "davids_score": round(float(self.davids_score), 4),
            "norm_davids_score": round(float(self.norm_davids_score), 4),
            "out_degree": int(self.out_degree),
            "in_degree": int(self.in_degree),
            "weighted_out": round(float(self.weighted_out), 4),
            "weighted_in": round(float(self.weighted_in), 4),
        }


@dataclass(frozen=True)
class SocialHierarchyReport:
    """Group-level social dominance hierarchy, sociomatrix, and Elo history."""

    subjects: Tuple[str, ...]
    interaction_count: int
    dyad_count: int
    known_dyads: int
    unknown_dyads: int
    landau_h: float
    landau_h_prime: float
    reciprocity: float
    sociomatrix: Dict[str, Dict[str, float]]
    individuals: Tuple[IndividualDominanceRow, ...]
    elo_history: Dict[str, Tuple[Tuple[float, float], ...]]
    steepness: float = 0.0
    triangle_transitivity: Optional[float] = None
    elo_stability: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": "social_hierarchy_report/v1",
            "subjects": list(self.subjects),
            "interaction_count": int(self.interaction_count),
            "dyad_count": int(self.dyad_count),
            "known_dyads": int(self.known_dyads),
            "unknown_dyads": int(self.unknown_dyads),
            "landau_h": round(float(self.landau_h), 6),
            "landau_h_prime": round(float(self.landau_h_prime), 6),
            "reciprocity": round(float(self.reciprocity), 6),
            "steepness": round(float(self.steepness), 6),
            "triangle_transitivity": (
                round(float(self.triangle_transitivity), 6)
                if self.triangle_transitivity is not None
                else None
            ),
            "elo_stability": round(float(self.elo_stability), 6),
            "sociomatrix": self.sociomatrix,
            "individuals": [row.to_dict() for row in self.individuals],
            "elo_history": {
                subj: [[round(t, 4), round(r, 3)] for t, r in hist]
                for subj, hist in self.elo_history.items()
            },
        }


def load_interactions_csv(
    csv_path: Path | str,
    *,
    behaviors: Optional[Sequence[str]] = None,
) -> List[DirectedInteraction]:
    """Load directed interactions from CSV (supports ``winner/loser`` or ``actor/recipient`` columns)."""
    src = Path(csv_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Interactions CSV not found: {src}")
    beh_filter = (
        {str(b).strip().lower() for b in behaviors if str(b).strip()}
        if behaviors
        else None
    )
    out: List[DirectedInteraction] = []
    with src.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise SocialHierarchyError(f"Interactions CSV has no header: {src}")
        norm_map = {str(col).strip().lower(): col for col in reader.fieldnames if col}
        win_col = (
            norm_map.get("winner")
            or norm_map.get("actor")
            or norm_map.get("initiator")
            or norm_map.get("source")
            or norm_map.get("subject")
        )
        lose_col = (
            norm_map.get("loser")
            or norm_map.get("recipient")
            or norm_map.get("target")
            or norm_map.get("partner")
        )
        if not win_col or not lose_col:
            raise SocialHierarchyError(
                f"Interactions CSV must include winner/loser or actor/recipient columns: {src}"
            )
        t_col = (
            norm_map.get("timestamp_s")
            or norm_map.get("time_s")
            or norm_map.get("start_s")
            or norm_map.get("recording time")
            or norm_map.get("time")
            or norm_map.get("frame")
        )
        beh_col = norm_map.get("behavior") or norm_map.get("interaction")
        w_col = norm_map.get("weight")

        for idx, row in enumerate(reader):
            w_name = str(row.get(win_col) or "").strip()
            l_name = str(row.get(lose_col) or "").strip()
            if not w_name or not l_name or w_name == l_name:
                continue
            beh = (
                str(row.get(beh_col) or "dominance").strip() if beh_col else "dominance"
            )
            if beh_filter is not None and beh.lower() not in beh_filter:
                continue
            t_val = float(idx)
            if t_col and str(row.get(t_col) or "").strip():
                try:
                    parsed_t = float(str(row[t_col]).strip())
                    if math.isfinite(parsed_t):
                        t_val = parsed_t
                except ValueError:
                    t_val = float(idx)
            wt = 1.0
            if w_col and str(row.get(w_col) or "").strip():
                try:
                    parsed_w = float(str(row[w_col]).strip())
                    if math.isfinite(parsed_w) and parsed_w >= 0.0:
                        wt = parsed_w
                except ValueError:
                    wt = 1.0
            out.append(
                DirectedInteraction(
                    winner=w_name,
                    loser=l_name,
                    timestamp_s=t_val,
                    behavior=beh,
                    weight=wt,
                )
            )
    if not out:
        raise SocialHierarchyError(f"No valid directed interactions found in {src}.")
    return out


def extract_directed_social_interactions_from_tracking(
    tracking_csv: Path | str,
    *,
    fps: float = 30.0,
    px_per_cm: Optional[float] = None,
    contact_distance: Optional[float] = None,
    chase_distance: Optional[float] = None,
    speed_threshold: Optional[float] = None,
    min_bout_frames: int = 3,
    include_affiliative: bool = False,
) -> List[DirectedInteraction]:
    """Derive directed social primitives (chase, displacement, approach, retreat) from tracking CSV.

    Units are automatically scaled to cm when ``px_per_cm`` is provided, otherwise pixels.
    """
    src = Path(tracking_csv).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Tracking CSV not found: {src}")

    fps_val = float(fps) if float(fps) > 0.0 else 30.0
    scale = (
        1.0 / float(px_per_cm)
        if (px_per_cm is not None and float(px_per_cm) > 0.0)
        else 1.0
    )
    use_cm = px_per_cm is not None and float(px_per_cm) > 0.0
    contact_thr = (
        float(contact_distance)
        if contact_distance is not None
        else (8.0 if use_cm else 80.0)
    )
    chase_thr = (
        float(chase_distance) if chase_distance is not None else contact_thr * 3.0
    )
    spd_thr = (
        float(speed_threshold)
        if speed_threshold is not None
        else (5.0 if use_cm else 50.0)
    )

    tracks: Dict[str, Dict[int, Tuple[float, float]]] = {}
    with src.open("r", encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            inst = str(
                row.get("instance_name")
                or row.get("track_id")
                or row.get("subject")
                or ""
            ).strip()
            fr_raw = row.get("frame_number") or row.get("frame")
            if not inst or fr_raw is None or str(fr_raw).strip() == "":
                continue
            try:
                fr = int(float(fr_raw))
            except ValueError:
                continue
            cx_s = row.get("cx")
            cy_s = row.get("cy")
            try:
                if cx_s not in (None, "") and cy_s not in (None, ""):
                    cx, cy = float(cx_s), float(cy_s)
                else:
                    cx = 0.5 * (float(row["x1"]) + float(row["x2"]))
                    cy = 0.5 * (float(row["y1"]) + float(row["y2"]))
            except (KeyError, TypeError, ValueError):
                continue
            if math.isfinite(cx) and math.isfinite(cy):
                tracks.setdefault(inst, {})[fr] = (cx * scale, cy * scale)

    subjects = sorted(tracks.keys())
    if len(subjects) < 2:
        raise SocialHierarchyError(
            "Extracting directed social interactions requires at least 2 tracked animals."
        )

    # Precompute frame velocities per animal without crossing frame gaps > 2
    vels: Dict[str, Dict[int, Tuple[float, float, float]]] = {}
    for subj in subjects:
        f_list = sorted(tracks[subj].keys())
        v_map: Dict[int, Tuple[float, float, float]] = {}
        for i in range(1, len(f_list)):
            f_prev, f_curr = f_list[i - 1], f_list[i]
            df = f_curr - f_prev
            if df <= 0 or df > 2:
                continue
            dt = float(df) / fps_val
            x0, y0 = tracks[subj][f_prev]
            x1, y1 = tracks[subj][f_curr]
            vx = (x1 - x0) / dt
            vy = (y1 - y0) / dt
            v_map[f_curr] = (vx, vy, math.hypot(vx, vy))
        vels[subj] = v_map

    events: List[DirectedInteraction] = []
    min_f = max(1, int(min_bout_frames))

    def _emit_bouts(
        frames_list: List[int], winner: str, loser: str, behavior: str
    ) -> None:
        if not frames_list:
            return
        frames_list.sort()
        start = frames_list[0]
        prev = frames_list[0]
        count = 1
        for f in frames_list[1:] + [frames_list[-1] + 999]:
            if f - prev <= 2:
                prev = f
                count += 1
            else:
                if count >= min_f:
                    events.append(
                        DirectedInteraction(
                            winner=winner,
                            loser=loser,
                            timestamp_s=float(start) / fps_val,
                            behavior=behavior,
                            weight=1.0,
                        )
                    )
                start = f
                prev = f
                count = 1

    for idx_a in range(len(subjects)):
        for idx_b in range(idx_a + 1, len(subjects)):
            sa, sb = subjects[idx_a], subjects[idx_b]
            shared = sorted(set(tracks[sa].keys()) & set(tracks[sb].keys()))
            if len(shared) < min_f:
                continue

            chase_ab: List[int] = []
            chase_ba: List[int] = []
            approach_ab: List[int] = []
            approach_ba: List[int] = []
            retreat_ab: List[int] = []
            retreat_ba: List[int] = []
            huddle_frames: List[int] = []

            for f in shared:
                xa, ya = tracks[sa][f]
                xb, yb = tracks[sb][f]
                dx = xb - xa
                dy = yb - ya
                dist = math.hypot(dx, dy)
                if dist <= 1e-6:
                    if include_affiliative:
                        huddle_frames.append(f)
                    continue
                ux, uy = dx / dist, dy / dist
                vxa, vya, spda = vels[sa].get(f, (0.0, 0.0, 0.0))
                vxb, vyb, spdb = vels[sb].get(f, (0.0, 0.0, 0.0))

                # Projections along A -> B axis
                proj_a_to_b = vxa * ux + vya * uy
                proj_b_away_a = vxb * ux + vyb * uy
                proj_b_to_a = -proj_b_away_a
                proj_a_away_b = -proj_a_to_b

                if dist <= chase_thr:
                    # Chase: pursuer moves toward target while target flees in same direction
                    if proj_a_to_b >= spd_thr and proj_b_away_a >= 0.7 * spd_thr:
                        chase_ab.append(f)
                    elif proj_b_to_a >= spd_thr and proj_a_away_b >= 0.7 * spd_thr:
                        chase_ba.append(f)
                    elif proj_a_to_b >= spd_thr and spdb < 0.4 * spd_thr:
                        approach_ab.append(f)
                    elif proj_b_to_a >= spd_thr and spda < 0.4 * spd_thr:
                        approach_ba.append(f)
                    elif (
                        dist <= contact_thr * 1.5
                        and proj_b_away_a >= spd_thr
                        and spda < 0.5 * spd_thr
                    ):
                        retreat_ab.append(f)
                    elif (
                        dist <= contact_thr * 1.5
                        and proj_a_away_b >= spd_thr
                        and spdb < 0.5 * spd_thr
                    ):
                        retreat_ba.append(f)
                    elif (
                        include_affiliative
                        and dist <= contact_thr
                        and spda < 0.25 * spd_thr
                        and spdb < 0.25 * spd_thr
                    ):
                        huddle_frames.append(f)

            _emit_bouts(chase_ab, sa, sb, "chase")
            _emit_bouts(chase_ba, sb, sa, "chase")
            _emit_bouts(retreat_ab, sa, sb, "displacement")
            _emit_bouts(retreat_ba, sb, sa, "displacement")
            _emit_bouts(approach_ab, sa, sb, "approach")
            _emit_bouts(approach_ba, sb, sa, "approach")
            if include_affiliative:
                _emit_bouts(huddle_frames, sa, sb, "huddle")

    events.sort(key=lambda e: (e.timestamp_s, e.winner, e.loser, e.behavior))
    return events


def analyze_social_hierarchy(
    interactions: Iterable[DirectedInteraction],
    *,
    subjects: Optional[Sequence[str]] = None,
    initial_elo: float = 1000.0,
    k_factor: float = 100.0,
) -> SocialHierarchyReport:
    """Compute Elo ratings, Normalized David's Scores, Landau's h', and directed network stats."""
    events = [
        ev
        for ev in interactions
        if str(ev.winner).strip()
        and str(ev.loser).strip()
        and str(ev.winner).strip() != str(ev.loser).strip()
        and math.isfinite(float(ev.weight))
        and float(ev.weight) > 0.0
    ]
    if not events:
        raise SocialHierarchyError(
            "At least one positive-weight directed interaction between two distinct subjects is required."
        )
    events.sort(key=lambda ev: float(ev.timestamp_s))

    subj_set = {str(s).strip() for s in (subjects or ()) if str(s).strip()}
    for ev in events:
        subj_set.add(str(ev.winner).strip())
        subj_set.add(str(ev.loser).strip())
    ordered_subjs = sorted(subj_set)
    n = len(ordered_subjs)
    idx_of = {s: i for i, s in enumerate(ordered_subjs)}

    # Sociomatrix & Elo rating evolution
    mat = np.zeros((n, n), dtype=np.float64)
    wins_cnt = np.zeros(n, dtype=np.int64)
    losses_cnt = np.zeros(n, dtype=np.int64)
    elo = {s: float(initial_elo) for s in ordered_subjs}
    t0 = float(events[0].timestamp_s)
    history: Dict[str, List[Tuple[float, float]]] = {
        s: [(t0, float(initial_elo))] for s in ordered_subjs
    }
    k_val = float(k_factor)

    for ev in events:
        winner_name = str(ev.winner).strip()
        loser_name = str(ev.loser).strip()
        wi, li = idx_of[winner_name], idx_of[loser_name]
        wt = float(ev.weight)
        mat[wi, li] += wt
        wins_cnt[wi] += 1
        losses_cnt[li] += 1

        # Elo update (Albers & de Vries / Neumann et al.)
        p_win = 1.0 / (
            1.0 + math.pow(10.0, (elo[loser_name] - elo[winner_name]) / 400.0)
        )
        delta = k_val * (1.0 - p_win) * wt
        elo[winner_name] += delta
        elo[loser_name] -= delta
        history[winner_name].append((float(ev.timestamp_s), elo[winner_name]))
        history[loser_name].append((float(ev.timestamp_s), elo[loser_name]))

    # Neumann et al. (2011) Elo Stability Index S across sequential interactions
    # Weighted rank changes between consecutive timestamps: S = 1 - sum(C_i * w_i) / sum(N_i)
    elo_track = {s: float(initial_elo) for s in ordered_subjs}
    prev_ranks: Optional[Dict[str, int]] = None
    weighted_rank_changes = 0.0
    total_rank_steps = 0.0
    if n >= 2 and len(events) >= 2:
        for ev in events:
            w_name = str(ev.winner).strip()
            l_name = str(ev.loser).strip()
            wt = float(ev.weight)
            p_win = 1.0 / (
                1.0 + math.pow(10.0, (elo_track[l_name] - elo_track[w_name]) / 400.0)
            )
            delta = k_val * (1.0 - p_win) * wt
            elo_track[w_name] += delta
            elo_track[l_name] -= delta
            ranked_now = sorted(ordered_subjs, key=lambda s: (-elo_track[s], s))
            cur_ranks = {s: r_idx for r_idx, s in enumerate(ranked_now, start=1)}
            if prev_ranks is not None:
                c_step = sum(abs(cur_ranks[s] - prev_ranks[s]) for s in ordered_subjs)
                if c_step > 0:
                    # Standardize top-rank weight in (0, 1] following Neumann et al. (2011)
                    top_changed = min(
                        min(cur_ranks[s], prev_ranks[s])
                        for s in ordered_subjs
                        if cur_ranks[s] != prev_ranks[s]
                    )
                    w_top = float(n - top_changed + 1) / float(n)
                    # Maximum possible sum(|delta rank|) for n individuals is floor(n^2 / 2)
                    max_step_c = max(1.0, float((n * n) // 2))
                    weighted_rank_changes += (float(c_step) / max_step_c) * w_top
                total_rank_steps += 1.0
            prev_ranks = cur_ranks
    elo_stability = (
        max(0.0, min(1.0, 1.0 - weighted_rank_changes / total_rank_steps))
        if total_rank_steps > 0.0
        else 1.0
    )

    # Dyadic proportions P_ij and David's Score (de Vries et al., 2006)
    p_mat = np.zeros((n, n), dtype=np.float64)
    known_dyads = 0
    unknown_dyads = 0
    recip_dyads = 0
    dominance_wins_v = np.zeros(n, dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            nij = mat[i, j] + mat[j, i]
            if nij > 0.0:
                known_dyads += 1
                p_mat[i, j] = mat[i, j] / nij
                p_mat[j, i] = mat[j, i] / nij
                if mat[i, j] > 0.0 and mat[j, i] > 0.0:
                    recip_dyads += 1
                if mat[i, j] > mat[j, i]:
                    dominance_wins_v[i] += 1.0
                elif mat[j, i] > mat[i, j]:
                    dominance_wins_v[j] += 1.0
                else:
                    dominance_wins_v[i] += 0.5
                    dominance_wins_v[j] += 0.5
            else:
                unknown_dyads += 1
                # Landau (1951) / de Vries (1995): unobserved dyads contribute
                # 0.5 each so sum(v_i) = n(n-1)/2 and h remains bounded in [0, 1].
                dominance_wins_v[i] += 0.5
                dominance_wins_v[j] += 0.5

    w_vec = np.sum(p_mat, axis=1)
    l_vec = np.sum(p_mat, axis=0)
    w2_vec = p_mat @ w_vec
    l2_vec = p_mat.T @ l_vec
    ds_vec = w_vec + w2_vec - l_vec - l2_vec
    norm_ds_vec = (ds_vec + 0.5 * n * (n - 1)) / float(max(1, n))

    # Landau's linearity h and corrected h' (de Vries, 1995)
    total_dyads = n * (n - 1) // 2
    if n >= 3:
        denom = float(n**3 - n)
        mean_v = 0.5 * float(n - 1)
        landau_h = (12.0 / denom) * float(np.sum((dominance_wins_v - mean_v) ** 2))
        # Account for unknown relationships in h'
        landau_h_prime = min(1.0, landau_h + (6.0 / denom) * float(unknown_dyads))
    elif n == 2:
        landau_h = 1.0 if abs(mat[0, 1] - mat[1, 0]) > 0 else 0.0
        landau_h_prime = landau_h
    else:
        landau_h = 0.0
        landau_h_prime = 0.0

    reciprocity = (float(recip_dyads) / float(known_dyads)) if known_dyads > 0 else 0.0

    # David's Score steepness (de Vries et al., 2006): OLS slope of NormDS vs ascending rank
    if n >= 2:
        sorted_nds = np.sort(norm_ds_vec)
        rank_x = np.arange(1, n + 1, dtype=np.float64)
        xm = float(np.mean(rank_x))
        ym = float(np.mean(sorted_nds))
        denom_x = float(np.sum((rank_x - xm) ** 2))
        steepness = (
            max(
                0.0,
                min(1.0, float(np.sum((rank_x - xm) * (sorted_nds - ym))) / denom_x),
            )
            if denom_x > 1e-12
            else 0.0
        )
    else:
        steepness = 0.0

    # Triangle transitivity t_tri (Shizuka & McDonald, 2012) over complete asymmetric triads
    triangle_transitivity: Optional[float] = None
    if n >= 3:
        n_tri = 0
        n_trans = 0
        for i in range(n):
            for j in range(i + 1, n):
                if mat[i, j] == mat[j, i]:
                    continue
                ij = 1 if mat[i, j] > mat[j, i] else -1
                for k_idx in range(j + 1, n):
                    if mat[i, k_idx] == mat[k_idx, i] or mat[j, k_idx] == mat[k_idx, j]:
                        continue
                    ik = 1 if mat[i, k_idx] > mat[k_idx, i] else -1
                    jk = 1 if mat[j, k_idx] > mat[k_idx, j] else -1
                    n_tri += 1
                    # Cyclic iff (i>j>k>i) -> (ij=1, jk=1, ik=-1) or (i<j<k<i) -> (-1, -1, 1)
                    is_cyclic = (ij == 1 and jk == 1 and ik == -1) or (
                        ij == -1 and jk == -1 and ik == 1
                    )
                    if not is_cyclic:
                        n_trans += 1
        if n_tri > 0:
            p_t = float(n_trans) / float(n_tri)
            triangle_transitivity = max(-1.0, min(1.0, 4.0 * (p_t - 0.75)))

    # Rank subjects by Normalized David's Score (tie-break by Elo, then name)
    rank_order = sorted(
        range(n),
        key=lambda i: (
            -float(norm_ds_vec[i]),
            -float(elo[ordered_subjs[i]]),
            ordered_subjs[i],
        ),
    )
    indiv_rows: List[IndividualDominanceRow] = []
    for rank_idx, i in enumerate(rank_order, start=1):
        s = ordered_subjs[i]
        tot_i = int(wins_cnt[i] + losses_cnt[i])
        indiv_rows.append(
            IndividualDominanceRow(
                subject=s,
                rank=rank_idx,
                wins=int(wins_cnt[i]),
                losses=int(losses_cnt[i]),
                win_rate=(float(wins_cnt[i]) / float(tot_i)) if tot_i > 0 else 0.0,
                elo_rating=float(elo[s]),
                davids_score=float(ds_vec[i]),
                norm_davids_score=float(norm_ds_vec[i]),
                out_degree=int(np.sum(mat[i, :] > 0.0)),
                in_degree=int(np.sum(mat[:, i] > 0.0)),
                weighted_out=float(np.sum(mat[i, :])),
                weighted_in=float(np.sum(mat[:, i])),
            )
        )

    socio_dict = {
        ordered_subjs[i]: {
            ordered_subjs[j]: round(float(mat[i, j]), 4) for j in range(n)
        }
        for i in range(n)
    }

    return SocialHierarchyReport(
        subjects=tuple(ordered_subjs),
        interaction_count=len(events),
        dyad_count=total_dyads,
        known_dyads=known_dyads,
        unknown_dyads=unknown_dyads,
        landau_h=landau_h,
        landau_h_prime=landau_h_prime,
        reciprocity=reciprocity,
        sociomatrix=socio_dict,
        individuals=tuple(indiv_rows),
        elo_history={s: tuple(h) for s, h in history.items()},
        steepness=steepness,
        triangle_transitivity=triangle_transitivity,
        elo_stability=elo_stability,
    )


def _xml_escape(text: object) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def render_elo_trajectories_svg(
    report: SocialHierarchyReport,
    *,
    width: int = 860,
    height: int = 320,
) -> str:
    """Render deterministic SVG Elo rating trajectories across time."""
    all_pts = [pt for hist in report.elo_history.values() for pt in hist]
    if not all_pts:
        return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}"></svg>'
    ts = [p[0] for p in all_pts]
    rs = [p[1] for p in all_pts]
    t0, t1 = min(ts), max(ts)
    r0, r1 = min(rs), max(rs)
    if t1 - t0 <= 1e-9:
        t1 = t0 + 1.0
    if r1 - r0 <= 1e-6:
        r0 -= 50.0
        r1 += 50.0
    pad_r = 0.08 * (r1 - r0)
    r0 -= pad_r
    r1 += pad_r

    left, right, top, bottom = 64.0, 140.0, 38.0, 36.0
    pw = max(120.0, float(width) - left - right)
    ph = max(80.0, float(height) - top - bottom)

    def _x(v: float) -> float:
        return left + ((v - t0) / (t1 - t0)) * pw

    def _y(v: float) -> float:
        return top + (1.0 - (v - r0) / (r1 - r0)) * ph

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{left:.1f}" y="22" font-family="Helvetica, Arial, sans-serif" font-size="14" font-weight="600" fill="#0f172a">Elo Rating Trajectories (Landau h\' = {report.landau_h_prime:.3f}, n = {report.interaction_count})</text>',
        f'<rect x="{left:.1f}" y="{top:.1f}" width="{pw:.1f}" height="{ph:.1f}" fill="#f8fafc" stroke="#cbd5e1"/>',
    ]
    for idx, row in enumerate(report.individuals):
        col = _DEFAULT_PALETTE[idx % len(_DEFAULT_PALETTE)]
        hist = report.elo_history.get(row.subject, ())
        if len(hist) >= 2:
            pts_str = " ".join(f"{_x(tv):.1f},{_y(rv):.1f}" for tv, rv in hist)
            svg.append(
                f'<polyline fill="none" stroke="{col}" stroke-width="2.0" points="{pts_str}"/>'
            )
        ly = top + 16.0 + idx * 18.0
        svg.append(
            f'<text x="{left + pw + 10:.1f}" y="{ly:.1f}" font-family="Helvetica, Arial, sans-serif" font-size="11" fill="{col}">#{row.rank} {_xml_escape(row.subject)} ({row.elo_rating:.0f})</text>'
        )
    svg.append("</svg>")
    return "\n".join(svg)


def render_dominance_network_svg(
    report: SocialHierarchyReport,
    *,
    width: int = 560,
    height: int = 420,
) -> str:
    """Render deterministic circular directed dominance network SVG."""
    n = len(report.individuals)
    if n == 0:
        return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}"></svg>'
    cx, cy = float(width) * 0.5, float(height) * 0.54
    rad = min(width, height) * 0.34
    positions: Dict[str, Tuple[float, float]] = {}
    for idx, row in enumerate(report.individuals):
        ang = -0.5 * math.pi + 2.0 * math.pi * float(idx) / float(n)
        positions[row.subject] = (cx + rad * math.cos(ang), cy + rad * math.sin(ang))

    max_w = max(
        (
            v
            for row_map in report.sociomatrix.values()
            for v in row_map.values()
            if v > 0
        ),
        default=1.0,
    )
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        '<defs><marker id="dom-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/></marker></defs>',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="20" y="24" font-family="Helvetica, Arial, sans-serif" font-size="14" font-weight="600" fill="#0f172a">Directed Dominance Network (h\' = {report.landau_h_prime:.3f}, reciprocity = {report.reciprocity:.2f})</text>',
    ]
    for src, targets in report.sociomatrix.items():
        if src not in positions:
            continue
        x1, y1 = positions[src]
        for dst, wt in targets.items():
            if wt <= 0 or dst not in positions or src == dst:
                continue
            x2, y2 = positions[dst]
            dx, dy = x2 - x1, y2 - y1
            dist = max(1e-6, math.hypot(dx, dy))
            ux, uy = dx / dist, dy / dist
            sx, sy = x1 + ux * 24.0, y1 + uy * 24.0
            ex, ey = x2 - ux * 26.0, y2 - uy * 26.0
            sw = 1.0 + 4.0 * (float(wt) / float(max_w))
            svg.append(
                f'<line x1="{sx:.1f}" y1="{sy:.1f}" x2="{ex:.1f}" y2="{ey:.1f}" stroke="#64748b" stroke-opacity="0.72" stroke-width="{sw:.1f}" marker-end="url(#dom-arrow)"/>'
            )

    for idx, row in enumerate(report.individuals):
        px, py = positions[row.subject]
        col = _DEFAULT_PALETTE[idx % len(_DEFAULT_PALETTE)]
        node_r = 16.0 + 8.0 * (float(n - row.rank + 1) / float(max(1, n)))
        svg.append(
            f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{node_r:.1f}" fill="{col}" fill-opacity="0.9" stroke="#ffffff" stroke-width="2"/>'
        )
        svg.append(
            f'<text x="{px:.1f}" y="{py + 4:.1f}" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="10" font-weight="700" fill="#ffffff">{_xml_escape(row.subject)}</text>'
        )
    svg.append("</svg>")
    return "\n".join(svg)


def write_social_hierarchy_report(
    report: SocialHierarchyReport,
    output_dir: Path | str,
) -> Dict[str, str]:
    """Write JSON, individual summary CSV, Elo SVG, and network SVG atomically."""
    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "social_hierarchy_report.json"
    csv_path = out / "social_hierarchy_individuals.csv"
    elo_svg = out / "social_hierarchy_elo.svg"
    net_svg = out / "social_hierarchy_network.svg"

    atomic_write_json(json_path, report.to_dict())
    buf = io.StringIO()
    cols = [
        "rank",
        "subject",
        "wins",
        "losses",
        "win_rate",
        "elo_rating",
        "davids_score",
        "norm_davids_score",
        "out_degree",
        "in_degree",
        "weighted_out",
        "weighted_in",
    ]
    writer = csv.DictWriter(buf, fieldnames=cols)
    writer.writeheader()
    for row in report.individuals:
        writer.writerow(row.to_dict())
    atomic_write_text(csv_path, buf.getvalue(), encoding="utf-8")
    atomic_write_text(elo_svg, render_elo_trajectories_svg(report), encoding="utf-8")
    atomic_write_text(net_svg, render_dominance_network_svg(report), encoding="utf-8")
    return {
        "json": str(json_path),
        "csv": str(csv_path),
        "elo_svg": str(elo_svg),
        "network_svg": str(net_svg),
    }


# ---------------------------------------------------------------------------
# Multi-Assay & Longitudinal Rank Stability, Confound Audits & Pose Primitives
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AssayPairwiseStabilityRow:
    """Pairwise rank consistency and rank-order correlation between two assays or days."""

    assay_a: str
    assay_b: str
    n_subjects: int
    exact_consistency_pct: float
    spearman_rho: float
    spearman_p: float
    kendall_tau_b: float
    kendall_p: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "assay_a": self.assay_a,
            "assay_b": self.assay_b,
            "n_subjects": int(self.n_subjects),
            "exact_consistency_pct": round(float(self.exact_consistency_pct), 4),
            "spearman_rho": round(float(self.spearman_rho), 6),
            "spearman_p": round(float(self.spearman_p), 6),
            "kendall_tau_b": round(float(self.kendall_tau_b), 6),
            "kendall_p": round(float(self.kendall_p), 6),
        }


@dataclass(frozen=True)
class SubjectRankStabilityRow:
    """Per-subject longitudinal rank trajectory summary across trials or assays."""

    subject: str
    ranks_by_assay: Dict[str, float]
    mean_rank: float
    min_rank: float
    max_rank: float
    rank_flips: int
    fully_congruent: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "subject": self.subject,
            "ranks_by_assay": {
                k: round(float(v), 4) for k, v in self.ranks_by_assay.items()
            },
            "mean_rank": round(float(self.mean_rank), 4),
            "min_rank": round(float(self.min_rank), 4),
            "max_rank": round(float(self.max_rank), 4),
            "rank_flips": int(self.rank_flips),
            "fully_congruent": bool(self.fully_congruent),
        }


@dataclass(frozen=True)
class MultiAssayHierarchyStabilityReport:
    """Cross-assay / multi-day social rank-order stability report (e.g. FPCT + Tube Test + WST)."""

    assays: Tuple[str, ...]
    subjects: Tuple[str, ...]
    kendall_w: float
    kendall_w_chi2: float
    kendall_w_p: float
    mean_pairwise_consistency_pct: float
    fully_congruent_subject_pct: float
    total_rank_flips: int
    pairwise: Tuple[AssayPairwiseStabilityRow, ...]
    subject_rows: Tuple[SubjectRankStabilityRow, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": "multi_assay_hierarchy_stability/v1",
            "assays": list(self.assays),
            "subjects": list(self.subjects),
            "kendall_w": round(float(self.kendall_w), 6),
            "kendall_w_chi2": round(float(self.kendall_w_chi2), 6),
            "kendall_w_p": round(float(self.kendall_w_p), 6),
            "mean_pairwise_consistency_pct": round(
                float(self.mean_pairwise_consistency_pct), 4
            ),
            "fully_congruent_subject_pct": round(
                float(self.fully_congruent_subject_pct), 4
            ),
            "total_rank_flips": int(self.total_rank_flips),
            "pairwise": [row.to_dict() for row in self.pairwise],
            "subjects_detail": [row.to_dict() for row in self.subject_rows],
        }


def load_assay_rankings_csv(csv_path: Path | str) -> Dict[str, Dict[str, float]]:
    """Load multi-assay or multi-day rankings from wide or long CSV format.

    - Long format: columns ``assay`` (or ``trial``/``day``/``paradigm``), ``subject``, ``rank`` (or ``score``).
    - Wide format: ``subject`` column plus one numeric column per assay/day.
    """
    src = Path(csv_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Assay rankings CSV not found: {src}")
    with src.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise SocialHierarchyError(f"Assay rankings CSV has no header: {src}")
        norm = {str(c).strip().lower(): c for c in reader.fieldnames if c}
        subj_col = (
            norm.get("subject")
            or norm.get("animal")
            or norm.get("mouse")
            or norm.get("instance")
            or norm.get("id")
        )
        if not subj_col:
            raise SocialHierarchyError(
                f"Assay rankings CSV must contain a 'subject' (or animal/mouse) column: {src}"
            )
        assay_col = (
            norm.get("assay")
            or norm.get("paradigm")
            or norm.get("trial")
            or norm.get("day")
            or norm.get("session")
        )
        val_col = norm.get("rank") or norm.get("score") or norm.get("value")

        rankings: Dict[str, Dict[str, float]] = {}
        if assay_col and val_col:
            for row in reader:
                a_name = str(row.get(assay_col) or "").strip()
                s_name = str(row.get(subj_col) or "").strip()
                raw_v = str(row.get(val_col) or "").strip()
                if not a_name or not s_name or not raw_v:
                    continue
                try:
                    val = float(raw_v)
                except ValueError:
                    continue
                if math.isfinite(val):
                    rankings.setdefault(a_name, {})[s_name] = val
        else:
            assay_cols = [c for c in reader.fieldnames if c and c != subj_col]
            if len(assay_cols) < 2:
                raise SocialHierarchyError(
                    f"Wide assay rankings CSV must include at least 2 assay/day columns: {src}"
                )
            for row in reader:
                s_name = str(row.get(subj_col) or "").strip()
                if not s_name:
                    continue
                for col in assay_cols:
                    raw_v = str(row.get(col) or "").strip()
                    if not raw_v:
                        continue
                    try:
                        val = float(raw_v)
                    except ValueError:
                        continue
                    if math.isfinite(val):
                        rankings.setdefault(str(col).strip(), {})[s_name] = val

    if len(rankings) < 2:
        raise SocialHierarchyError(
            f"At least 2 assays/days with valid rankings are required in {src}."
        )
    return rankings


def _scores_to_ranks(
    values_by_subj: Mapping[str, float],
    subjects: Sequence[str],
    *,
    higher_is_more_dominant: bool = False,
) -> Dict[str, float]:
    """Convert raw ranks or dominance scores into canonical 1..N midranks (1 = most dominant)."""
    from annolid.behavior.stats import midranks_and_ties

    raw = np.array(
        [
            -float(values_by_subj[s])
            if higher_is_more_dominant
            else float(values_by_subj[s])
            for s in subjects
        ],
        dtype=np.float64,
    )
    ranks, _ = midranks_and_ties(raw)
    return {s: float(ranks[i]) for i, s in enumerate(subjects)}


def analyze_multi_assay_hierarchy_stability(
    assay_rankings: Mapping[str, Mapping[str, float]],
    *,
    assay_order: Optional[Sequence[str]] = None,
    higher_is_more_dominant: bool = False,
) -> MultiAssayHierarchyStabilityReport:
    """Evaluate longitudinal and cross-paradigm social rank-order stability.

    Accepts rankings (1 = most dominant) or dominance scores (set
    ``higher_is_more_dominant=True``) across ``m >= 2`` assays or days (e.g., FPCT,
    Tube Test, Warm Spot Test).
    """
    ordered_assays = (
        [str(a) for a in assay_order if a in assay_rankings]
        if assay_order is not None
        else list(assay_rankings.keys())
    )
    if len(ordered_assays) < 2:
        raise SocialHierarchyError(
            "Multi-assay rank stability requires at least 2 assays or trials."
        )

    shared_sets = [set(assay_rankings[a].keys()) for a in ordered_assays]
    common_subjects = sorted(set.intersection(*shared_sets)) if shared_sets else []
    if len(common_subjects) < 2:
        raise SocialHierarchyError(
            "Multi-assay rank stability requires at least 2 subjects shared across all assays."
        )

    canonical_ranks: Dict[str, Dict[str, float]] = {
        a: _scores_to_ranks(
            assay_rankings[a],
            common_subjects,
            higher_is_more_dominant=higher_is_more_dominant,
        )
        for a in ordered_assays
    }

    mat = np.array(
        [[canonical_ranks[a][s] for s in common_subjects] for a in ordered_assays],
        dtype=np.float64,
    )
    w_val, w_chi2, w_p = kendall_w(mat)

    pairwise_rows: List[AssayPairwiseStabilityRow] = []
    for i in range(len(ordered_assays)):
        for j in range(i + 1, len(ordered_assays)):
            a_i, a_j = ordered_assays[i], ordered_assays[j]
            ri = np.array([canonical_ranks[a_i][s] for s in common_subjects])
            rj = np.array([canonical_ranks[a_j][s] for s in common_subjects])
            exact_pct = 100.0 * float(np.mean(np.abs(ri - rj) <= 1e-9))
            rho, rho_p = spearman_rho(ri, rj)
            tau, tau_p = kendall_tau_b(ri, rj)
            pairwise_rows.append(
                AssayPairwiseStabilityRow(
                    assay_a=a_i,
                    assay_b=a_j,
                    n_subjects=len(common_subjects),
                    exact_consistency_pct=exact_pct,
                    spearman_rho=rho,
                    spearman_p=rho_p,
                    kendall_tau_b=tau,
                    kendall_p=tau_p,
                )
            )

    mean_consistency = (
        float(np.mean([r.exact_consistency_pct for r in pairwise_rows]))
        if pairwise_rows
        else 100.0
    )

    subj_rows: List[SubjectRankStabilityRow] = []
    total_flips = 0
    congruent_count = 0
    for s in common_subjects:
        seq = [canonical_ranks[a][s] for a in ordered_assays]
        flips = sum(
            1 for r_prev, r_cur in zip(seq[:-1], seq[1:]) if abs(r_cur - r_prev) > 1e-9
        )
        fully_ok = flips == 0
        total_flips += flips
        if fully_ok:
            congruent_count += 1
        subj_rows.append(
            SubjectRankStabilityRow(
                subject=s,
                ranks_by_assay={a: canonical_ranks[a][s] for a in ordered_assays},
                mean_rank=float(np.mean(seq)),
                min_rank=float(np.min(seq)),
                max_rank=float(np.max(seq)),
                rank_flips=flips,
                fully_congruent=fully_ok,
            )
        )
    subj_rows.sort(key=lambda row: (row.mean_rank, row.subject))

    return MultiAssayHierarchyStabilityReport(
        assays=tuple(ordered_assays),
        subjects=tuple(r.subject for r in subj_rows),
        kendall_w=w_val,
        kendall_w_chi2=w_chi2,
        kendall_w_p=w_p,
        mean_pairwise_consistency_pct=mean_consistency,
        fully_congruent_subject_pct=100.0
        * float(congruent_count)
        / float(len(common_subjects)),
        total_rank_flips=total_flips,
        pairwise=tuple(pairwise_rows),
        subject_rows=tuple(subj_rows),
    )


def render_rank_stability_heatmap_svg(
    report: MultiAssayHierarchyStabilityReport,
    *,
    cell_width: int = 78,
    cell_height: int = 34,
) -> str:
    """Render deterministic SVG rank-order heatmap across days or assays."""
    n_s = len(report.subject_rows)
    n_a = len(report.assays)
    if n_s == 0 or n_a == 0:
        return '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 80"></svg>'

    left, top, right, bottom = 110, 62, 24, 24
    width = max(420, left + n_a * cell_width + right)
    height = top + n_s * cell_height + bottom
    rank_colors = ("#1d4ed8", "#0ea5e9", "#f59e0b", "#ef4444", "#7c3aed", "#64748b")

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="16" y="24" font-family="Helvetica, Arial, sans-serif" font-size="13" font-weight="600" fill="#0f172a">Rank Stability Heatmap (Kendall W = {report.kendall_w:.3f}, p = {report.kendall_w_p:.4g}, consistency = {report.mean_pairwise_consistency_pct:.1f}%)</text>',
    ]
    for c_idx, a_name in enumerate(report.assays):
        cx = left + c_idx * cell_width + cell_width * 0.5
        svg.append(
            f'<text x="{cx:.1f}" y="{top - 10}" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="10" font-weight="600" fill="#334155">{_xml_escape(a_name)}</text>'
        )

    for r_idx, row in enumerate(report.subject_rows):
        ry = top + r_idx * cell_height
        svg.append(
            f'<text x="{left - 10}" y="{ry + cell_height * 0.62:.1f}" text-anchor="end" font-family="Helvetica, Arial, sans-serif" font-size="11" font-weight="600" fill="#0f172a">{_xml_escape(row.subject)}</text>'
        )
        for c_idx, a_name in enumerate(report.assays):
            rx = left + c_idx * cell_width
            rk = row.ranks_by_assay.get(a_name, 0.0)
            col_idx = max(0, min(len(rank_colors) - 1, int(round(rk)) - 1))
            fill = rank_colors[col_idx]
            svg.append(
                f'<rect x="{rx + 2}" y="{ry + 2}" width="{cell_width - 4}" height="{cell_height - 4}" rx="4" fill="{fill}" fill-opacity="0.88"/>'
            )
            lbl = f"#{int(rk)}" if abs(rk - round(rk)) <= 1e-6 else f"#{rk:.1f}"
            svg.append(
                f'<text x="{rx + cell_width * 0.5:.1f}" y="{ry + cell_height * 0.62:.1f}" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="11" font-weight="700" fill="#ffffff">{lbl}</text>'
            )
    svg.append("</svg>")
    return "\n".join(svg)


@dataclass(frozen=True)
class CompetitionConfoundAudit:
    """Methodological confound audit for dominance competition tests (e.g. FPCT / Tube Test)."""

    side_bias_left_wins: Optional[int] = None
    side_bias_total_trials: Optional[int] = None
    side_bias_p_value: Optional[float] = None
    training_baseline_mean_diff_s: Optional[float] = None
    training_baseline_paired_p: Optional[float] = None
    training_baseline_wilcoxon_p: Optional[float] = None
    opponent_presence_latency_delta_s: Optional[float] = None
    opponent_presence_paired_p: Optional[float] = None
    opponent_presence_wilcoxon_p: Optional[float] = None
    weight_rank_spearman_rho: Optional[float] = None
    weight_rank_p_value: Optional[float] = None
    stranger_chance_subjects: Dict[str, Dict[str, Any]] = None  # type: ignore[assignment]
    stranger_extreme_streak_count: int = 0
    warnings: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": "competition_confound_audit/v1",
            "side_bias": {
                "left_wins": self.side_bias_left_wins,
                "total_trials": self.side_bias_total_trials,
                "p_value": (
                    round(float(self.side_bias_p_value), 6)
                    if self.side_bias_p_value is not None
                    else None
                ),
            },
            "training_baseline_equivalence": {
                "winner_minus_loser_mean_s": (
                    round(float(self.training_baseline_mean_diff_s), 6)
                    if self.training_baseline_mean_diff_s is not None
                    else None
                ),
                "paired_t_p": (
                    round(float(self.training_baseline_paired_p), 6)
                    if self.training_baseline_paired_p is not None
                    else None
                ),
                "wilcoxon_p": (
                    round(float(self.training_baseline_wilcoxon_p), 6)
                    if self.training_baseline_wilcoxon_p is not None
                    else None
                ),
            },
            "opponent_presence_latency_effect": {
                "competition_minus_training_s": (
                    round(float(self.opponent_presence_latency_delta_s), 6)
                    if self.opponent_presence_latency_delta_s is not None
                    else None
                ),
                "paired_t_p": (
                    round(float(self.opponent_presence_paired_p), 6)
                    if self.opponent_presence_paired_p is not None
                    else None
                ),
                "wilcoxon_p": (
                    round(float(self.opponent_presence_wilcoxon_p), 6)
                    if self.opponent_presence_wilcoxon_p is not None
                    else None
                ),
            },
            "weight_rank_correlation": {
                "spearman_rho": (
                    round(float(self.weight_rank_spearman_rho), 6)
                    if self.weight_rank_spearman_rho is not None
                    else None
                ),
                "p_value": (
                    round(float(self.weight_rank_p_value), 6)
                    if self.weight_rank_p_value is not None
                    else None
                ),
            },
            "stranger_chance_control": {
                "subjects": dict(self.stranger_chance_subjects or {}),
                "extreme_streak_count": int(self.stranger_extreme_streak_count),
            },
            "warnings": list(self.warnings),
        }


def audit_competition_confounds(
    *,
    left_entry_wins: Optional[int] = None,
    total_side_trials: Optional[int] = None,
    winner_training_latencies_s: Optional[Sequence[float]] = None,
    loser_training_latencies_s: Optional[Sequence[float]] = None,
    solo_training_latencies_s: Optional[Sequence[float]] = None,
    competition_latencies_s: Optional[Sequence[float]] = None,
    subject_weights_g: Optional[Mapping[str, float]] = None,
    subject_ranks: Optional[Mapping[str, float]] = None,
    stranger_win_loss_counts: Optional[Mapping[str, Tuple[int, int]]] = None,
    alpha: float = 0.05,
) -> CompetitionConfoundAudit:
    """Audit common experimental confounds in social competition assays.

    Covers side-entry bias (exact binomial), winner vs. loser pre-test training
    equivalence, opponent-presence latency shift (e.g. female hesitation in FPCT),
    body-weight vs. rank correlation, and individual-level binomial chance tests
    for unfamiliar non-cagemate controls.
    """
    warnings: List[str] = []

    sb_p: Optional[float] = None
    if (
        left_entry_wins is not None
        and total_side_trials is not None
        and int(total_side_trials) > 0
    ):
        sb_p = binomial_test_exact(int(left_entry_wins), int(total_side_trials), 0.5)
        if sb_p < alpha:
            warnings.append(
                f"Significant side-entry bias detected ({left_entry_wins}/{total_side_trials} left wins, binomial p={sb_p:.4g})."
            )

    tb_diff: Optional[float] = None
    tb_tp: Optional[float] = None
    tb_wp: Optional[float] = None
    if (
        winner_training_latencies_s is not None
        and loser_training_latencies_s is not None
        and len(winner_training_latencies_s) >= 2
        and len(winner_training_latencies_s) == len(loser_training_latencies_s)
    ):
        _, tb_tp, tb_diff, _ = paired_t_test(
            loser_training_latencies_s, winner_training_latencies_s
        )
        _, tb_wp = wilcoxon_signed_rank_exact(
            loser_training_latencies_s, winner_training_latencies_s
        )
        if tb_tp < alpha or tb_wp < alpha:
            warnings.append(
                f"Pre-test training latency differs between eventual winners and losers (diff={tb_diff:+.3f}s, p_t={tb_tp:.4g}, p_w={tb_wp:.4g})."
            )

    opp_diff: Optional[float] = None
    opp_tp: Optional[float] = None
    opp_wp: Optional[float] = None
    if (
        solo_training_latencies_s is not None
        and competition_latencies_s is not None
        and len(solo_training_latencies_s) >= 2
        and len(solo_training_latencies_s) == len(competition_latencies_s)
    ):
        _, opp_tp, opp_diff, _ = paired_t_test(
            solo_training_latencies_s, competition_latencies_s
        )
        _, opp_wp = wilcoxon_signed_rank_exact(
            solo_training_latencies_s, competition_latencies_s
        )

    w_rho: Optional[float] = None
    w_p: Optional[float] = None
    if subject_weights_g and subject_ranks:
        common = sorted(set(subject_weights_g.keys()) & set(subject_ranks.keys()))
        if len(common) >= 3:
            ws = [float(subject_weights_g[s]) for s in common]
            rs = [float(subject_ranks[s]) for s in common]
            w_rho, w_p = spearman_rho(ws, rs)
            if w_p < alpha:
                warnings.append(
                    f"Body weight correlates significantly with social rank (Spearman rho={w_rho:.3f}, p={w_p:.4g})."
                )

    stranger_out: Dict[str, Dict[str, Any]] = {}
    extreme_streaks = 0
    if stranger_win_loss_counts:
        for subj, (wins, losses) in sorted(stranger_win_loss_counts.items()):
            w_i, l_i = max(0, int(wins)), max(0, int(losses))
            tot = w_i + l_i
            p_bin = binomial_test_exact(w_i, tot, 0.5) if tot > 0 else 1.0
            is_extreme = tot >= 4 and (w_i == tot or l_i == tot)
            if is_extreme:
                extreme_streaks += 1
            stranger_out[str(subj)] = {
                "wins": w_i,
                "losses": l_i,
                "trials": tot,
                "win_rate": round(float(w_i) / float(tot), 4) if tot > 0 else 0.0,
                "binomial_p": round(float(p_bin), 6),
                "extreme_streak": bool(is_extreme),
            }
        if extreme_streaks > 0:
            warnings.append(
                f"{extreme_streaks} unfamiliar control subject(s) exhibited unanimous win/loss streaks (>=4 trials); inspect individual dominance traits beyond group-average tests."
            )

    return CompetitionConfoundAudit(
        side_bias_left_wins=left_entry_wins,
        side_bias_total_trials=total_side_trials,
        side_bias_p_value=sb_p,
        training_baseline_mean_diff_s=tb_diff,
        training_baseline_paired_p=tb_tp,
        training_baseline_wilcoxon_p=tb_wp,
        opponent_presence_latency_delta_s=opp_diff,
        opponent_presence_paired_p=opp_tp,
        opponent_presence_wilcoxon_p=opp_wp,
        weight_rank_spearman_rho=w_rho,
        weight_rank_p_value=w_p,
        stranger_chance_subjects=stranger_out,
        stranger_extreme_streak_count=extreme_streaks,
        warnings=tuple(warnings),
    )


def extract_directed_social_interactions_from_pose(
    source: Any,
    *,
    source_format: str = "auto",
    fps: float = 30.0,
    px_per_cm: Optional[float] = None,
    contact_distance: Optional[float] = None,
    speed_threshold: Optional[float] = None,
    min_bout_frames: int = 3,
    min_confidence: Optional[float] = None,
    include_barrier_sniff: bool = True,
) -> List[DirectedInteraction]:
    """Derive heading-aware directed dominance events (push, retreat, chase, barrier_sniff) from pose tracks.

    Unlike centroid-only extraction, uses each animal's body heading vector
    (``posterior -> anterior``, e.g. ``tail_base -> nose``) to distinguish
    **forward pushing** (moving forward along own heading while opponent moves
    away/backward), **backward retreat** (Tube Test / FPCT withdrawal where an
    animal backs up opposite to its own heading), and **barrier_sniff**
    (oriented nose-to-nose inspection at low speed).
    """
    from annolid.annotation.pose_interop.converters import read_pose_dataset
    from annolid.annotation.pose_interop.model import PoseDataset

    dataset = (
        source
        if isinstance(source, PoseDataset)
        else read_pose_dataset(source, source_format=source_format)
    )
    fps_val = float(fps) if float(fps) > 0.0 else 30.0
    use_cm = px_per_cm is not None and float(px_per_cm) > 0.0
    scale = (1.0 / float(px_per_cm)) if use_cm else 1.0
    contact_thr = (
        float(contact_distance)
        if contact_distance is not None
        else (8.0 if use_cm else 80.0)
    )
    spd_thr = (
        float(speed_threshold)
        if speed_threshold is not None
        else (4.0 if use_cm else 40.0)
    )

    ant_candidates = ("nose", "snout", "muzzle", "head")
    post_candidates = ("tail_base", "tailbase", "root_tail", "rump", "centroid", "back")

    # tracks[subj][frame] = (cx, cy, nose_x, nose_y, hx, hy)
    tracks: Dict[str, Dict[int, Tuple[float, float, float, float, float, float]]] = {}
    for frame in sorted(dataset.frames, key=lambda f: int(f.frame_index)):
        fidx = int(frame.frame_index)
        for inst in frame.instances:
            name = str(inst.instance_name or "").strip()
            if not name:
                continue
            valid_pts: Dict[str, Tuple[float, float]] = {}
            for kp_name, pt in inst.keypoints.items():
                if not pt.is_valid or int(pt.visibility) <= 0:
                    continue
                if min_confidence is not None and pt.score is not None:
                    if float(pt.score) < float(min_confidence):
                        continue
                valid_pts[kp_name.lower()] = (float(pt.x) * scale, float(pt.y) * scale)
            if not valid_pts:
                continue
            cx = float(np.mean([p[0] for p in valid_pts.values()]))
            cy = float(np.mean([p[1] for p in valid_pts.values()]))
            ant_pt = next(
                (valid_pts[k] for k in ant_candidates if k in valid_pts), None
            )
            post_pt = next(
                (valid_pts[k] for k in post_candidates if k in valid_pts), None
            )
            nx, ny = ant_pt if ant_pt is not None else (cx, cy)
            if ant_pt is not None and post_pt is not None:
                hx_raw, hy_raw = ant_pt[0] - post_pt[0], ant_pt[1] - post_pt[1]
            elif ant_pt is not None:
                hx_raw, hy_raw = ant_pt[0] - cx, ant_pt[1] - cy
            else:
                hx_raw, hy_raw = 0.0, 0.0
            h_norm = math.hypot(hx_raw, hy_raw)
            hx, hy = (hx_raw / h_norm, hy_raw / h_norm) if h_norm > 1e-6 else (0.0, 0.0)
            tracks.setdefault(name, {})[fidx] = (cx, cy, nx, ny, hx, hy)

    subjects = sorted(tracks.keys())
    if len(subjects) < 2:
        raise SocialHierarchyError(
            "Pose-based social interaction extraction requires at least 2 tracked animals."
        )

    # Frame velocities without crossing frame gaps > 2
    vels: Dict[str, Dict[int, Tuple[float, float, float]]] = {}
    for subj in subjects:
        f_list = sorted(tracks[subj].keys())
        v_map: Dict[int, Tuple[float, float, float]] = {}
        for i in range(1, len(f_list)):
            f0, f1 = f_list[i - 1], f_list[i]
            df = f1 - f0
            if df <= 0 or df > 2:
                continue
            dt = float(df) / fps_val
            x0, y0 = tracks[subj][f0][0], tracks[subj][f0][1]
            x1, y1 = tracks[subj][f1][0], tracks[subj][f1][1]
            vx, vy = (x1 - x0) / dt, (y1 - y0) / dt
            v_map[f1] = (vx, vy, math.hypot(vx, vy))
        vels[subj] = v_map

    events: List[DirectedInteraction] = []
    min_f = max(1, int(min_bout_frames))
    cos_sniff = math.cos(math.radians(40.0))

    def _emit(frames_list: List[int], winner: str, loser: str, behavior: str) -> None:
        if not frames_list:
            return
        frames_list.sort()
        start = frames_list[0]
        prev = frames_list[0]
        cnt = 1
        for f in frames_list[1:] + [frames_list[-1] + 999]:
            if f - prev <= 2:
                prev = f
                cnt += 1
            else:
                if cnt >= min_f:
                    events.append(
                        DirectedInteraction(
                            winner=winner,
                            loser=loser,
                            timestamp_s=float(start) / fps_val,
                            behavior=behavior,
                            weight=1.0,
                        )
                    )
                start = f
                prev = f
                cnt = 1

    for idx_a in range(len(subjects)):
        for idx_b in range(idx_a + 1, len(subjects)):
            sa, sb = subjects[idx_a], subjects[idx_b]
            shared = sorted(set(tracks[sa].keys()) & set(tracks[sb].keys()))
            if len(shared) < min_f:
                continue

            push_ab: List[int] = []
            push_ba: List[int] = []
            retreat_ab: List[int] = []
            retreat_ba: List[int] = []
            sniff_ab: List[int] = []
            sniff_ba: List[int] = []

            for f in shared:
                cxa, cya, nxa, nya, hxa, hya = tracks[sa][f]
                cxb, cyb, nxb, nyb, hxb, hyb = tracks[sb][f]
                dx, dy = cxb - cxa, cyb - cya
                c_dist = math.hypot(dx, dy)
                n_dist = math.hypot(nxb - nxa, nyb - nya)
                if c_dist <= 1e-6:
                    continue
                ux, uy = dx / c_dist, dy / c_dist
                vxa, vya, spda = vels[sa].get(f, (0.0, 0.0, 0.0))
                vxb, vyb, spdb = vels[sb].get(f, (0.0, 0.0, 0.0))

                # Signed velocity along each animal's own anatomical body heading
                fwd_a = vxa * hxa + vya * hya
                fwd_b = vxb * hxb + vyb * hyb
                # Velocity along A -> B axis
                a_to_b = vxa * ux + vya * uy
                b_away_a = vxb * ux + vyb * uy
                b_to_a = -b_away_a
                a_away_b = -a_to_b

                near_interact = min(c_dist, n_dist) <= contact_thr * 2.0
                if not near_interact:
                    continue

                # Active forward push: winner moves forward along heading toward loser while loser retreats/backs away
                if (
                    fwd_a >= spd_thr
                    and a_to_b >= 0.7 * spd_thr
                    and (fwd_b <= -0.4 * spd_thr or b_away_a >= 0.5 * spd_thr)
                ):
                    push_ab.append(f)
                elif (
                    fwd_b >= spd_thr
                    and b_to_a >= 0.7 * spd_thr
                    and (fwd_a <= -0.4 * spd_thr or a_away_b >= 0.5 * spd_thr)
                ):
                    push_ba.append(f)
                # Backward withdrawal / Tube-test retreat (backing up opposite own heading)
                elif fwd_b <= -0.6 * spd_thr and fwd_a >= -0.2 * spd_thr:
                    retreat_ab.append(f)
                elif fwd_a <= -0.6 * spd_thr and fwd_b >= -0.2 * spd_thr:
                    retreat_ba.append(f)
                # Low-speed oriented barrier / nose-to-nose inspection
                elif include_barrier_sniff and n_dist <= contact_thr:
                    ndx, ndy = (
                        (nxb - nxa) / max(1e-6, n_dist),
                        (nyb - nya) / max(1e-6, n_dist),
                    )
                    if (hxa * ndx + hya * ndy) >= cos_sniff and spda < spd_thr:
                        sniff_ab.append(f)
                    if (hxb * (-ndx) + hyb * (-ndy)) >= cos_sniff and spdb < spd_thr:
                        sniff_ba.append(f)

            _emit(push_ab, sa, sb, "push")
            _emit(push_ba, sb, sa, "push")
            _emit(retreat_ab, sa, sb, "retreat")
            _emit(retreat_ba, sb, sa, "retreat")
            if include_barrier_sniff:
                _emit(sniff_ab, sa, sb, "barrier_sniff")
                _emit(sniff_ba, sb, sa, "barrier_sniff")

    events.sort(key=lambda e: (e.timestamp_s, e.winner, e.loser, e.behavior))
    return events
