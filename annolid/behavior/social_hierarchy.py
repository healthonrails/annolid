"""Social hierarchy, dominance rating (Elo, David's Score, Landau's h'), and network analytics.

Pure Python + NumPy + standalone SVG implementation (zero eager ``matplotlib`` or
``scipy`` dependencies) supporting group-housed ethology and behavioral neuroscience
assays (chase, displacement, attack, retreat, submission, win-loss matrices).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import io
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from annolid.utils.atomic_io import atomic_write_json, atomic_write_text

__all__ = [
    "SocialHierarchyError",
    "DirectedInteraction",
    "IndividualDominanceRow",
    "SocialHierarchyReport",
    "load_interactions_csv",
    "extract_directed_social_interactions_from_tracking",
    "analyze_social_hierarchy",
    "render_elo_trajectories_svg",
    "render_dominance_network_svg",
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
                    t_val = float(str(row[t_col]).strip())
                except ValueError:
                    t_val = float(idx)
            wt = 1.0
            if w_col and str(row.get(w_col) or "").strip():
                try:
                    wt = max(0.0, float(str(row[w_col]).strip()))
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
    ]
    if not events:
        raise SocialHierarchyError(
            "At least one directed interaction between two distinct subjects is required."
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
        wt = max(0.0, float(ev.weight))
        mat[wi, li] += wt
        wins_cnt[wi] += 1
        losses_cnt[li] += 1

        # Elo update (Albers & de Vries / Neumann et al.)
        p_win = 1.0 / (
            1.0 + math.pow(10.0, (elo[loser_name] - elo[winner_name]) / 400.0)
        )
        delta = k_val * (1.0 - p_win) * (wt if wt > 0 else 1.0)
        elo[winner_name] += delta
        elo[loser_name] -= delta
        history[winner_name].append((float(ev.timestamp_s), elo[winner_name]))
        history[loser_name].append((float(ev.timestamp_s), elo[loser_name]))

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
