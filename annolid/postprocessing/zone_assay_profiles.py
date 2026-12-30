from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Mapping, Sequence

from annolid.postprocessing.zone_schema import ZoneShapeSpec


@dataclass(frozen=True)
class ZoneAssayProfile:
    name: str
    title: str
    description: str
    allowed_access_states: frozenset[str] | None = None
    included_zone_kinds: frozenset[str] | None = None
    always_include_zone_kinds: frozenset[str] = field(
        default_factory=lambda: frozenset({"barrier_edge", "interaction_zone"})
    )
    respect_zone_phase: bool = False

    def _normalize(self, value: str | None) -> str:
        return str(value or "").strip().lower()

    def includes(self, spec: ZoneShapeSpec) -> bool:
        if getattr(spec, "is_exclusion_mask", False):
            return False
        zone_kind = self._normalize(spec.zone_kind)
        access_state = self._normalize(spec.access_state)
        phase = self._normalize(spec.phase)

        if (
            self.included_zone_kinds is not None
            and zone_kind not in self.included_zone_kinds
        ):
            if zone_kind not in self.always_include_zone_kinds:
                return False

        if self.respect_zone_phase and phase and phase not in {self.name, "custom"}:
            return False

        if self.allowed_access_states is not None:
            if zone_kind in self.always_include_zone_kinds:
                return True
            if access_state not in self.allowed_access_states:
                return False

        return True

    def filter_zone_specs(
        self, zone_specs: Sequence[ZoneShapeSpec]
    ) -> list[ZoneShapeSpec]:
        return [spec for spec in zone_specs if self.includes(spec)]


PROFILE_GENERIC = ZoneAssayProfile(
    name="generic",
    title="Generic",
    description="Analyze every explicit zone without applying access rules.",
    allowed_access_states=None,
    included_zone_kinds=None,
    respect_zone_phase=False,
)

PROFILE_PHASE_1 = ZoneAssayProfile(
    name="phase_1",
    title="Phase 1",
    description=(
        "Treat open chambers and open passageways as accessible while preserving "
        "barrier-edge and interaction zones."
    ),
    allowed_access_states=frozenset({"open", "accessible", "tethered", "unknown"}),
    included_zone_kinds=frozenset(
        {
            "chamber",
            "doorway",
            "passage",
            "connector_tube",
            "barrier_edge",
            "interaction_zone",
            "custom",
        }
    ),
    respect_zone_phase=False,
)

PROFILE_PHASE_2 = ZoneAssayProfile(
    name="phase_2",
    title="Phase 2",
    description="Treat all chambers and passageways as accessible while preserving barrier zones.",
    allowed_access_states=None,
    included_zone_kinds=frozenset(
        {
            "chamber",
            "doorway",
            "passage",
            "connector_tube",
            "barrier_edge",
            "interaction_zone",
            "custom",
        }
    ),
    respect_zone_phase=False,
)

PROFILE_OPEN_FIELD = ZoneAssayProfile(
    name="open_field",
    title="Open Field (OFT)",
    description=(
        "Open Field Test profile computing center vs. periphery occupancy, "
        "thigmotaxis index, center entries, and latency to first center entry."
    ),
    allowed_access_states=None,
    included_zone_kinds=None,
    respect_zone_phase=False,
)

PROFILE_ELEVATED_PLUS_MAZE = ZoneAssayProfile(
    name="elevated_plus_maze",
    title="Elevated Plus Maze (EPM)",
    description=(
        "Elevated Plus Maze profile computing open-arm time %, open-arm entry %, "
        "closed-arm metrics, center occupancy, and the composite EPM anxiety index."
    ),
    allowed_access_states=None,
    included_zone_kinds=None,
    respect_zone_phase=False,
)

PROFILE_THREE_CHAMBER = ZoneAssayProfile(
    name="three_chamber_social",
    title="Three-Chamber Social",
    description=(
        "Three-Chamber social approach / social novelty profile computing left vs. right "
        "chamber occupancy, stimulus cup interaction dwell, and sociability preference index."
    ),
    allowed_access_states=None,
    included_zone_kinds=None,
    respect_zone_phase=False,
)

PROFILE_NOVEL_OBJECT = ZoneAssayProfile(
    name="novel_object_recognition",
    title="Novel Object Recognition (NOR)",
    description=(
        "Novel Object Recognition / Object Location profile computing novel vs. familiar "
        "exploration time, Discrimination Index (DI), and Preference %."
    ),
    allowed_access_states=None,
    included_zone_kinds=None,
    respect_zone_phase=False,
)

PROFILE_Y_MAZE = ZoneAssayProfile(
    name="y_maze",
    title="Y-Maze Spontaneous Alternation",
    description=(
        "Y-Maze / T-Maze working-memory profile computing total arm entries, valid "
        "triplets, spontaneous alternations (ABC), and Spontaneous Alternation %."
    ),
    allowed_access_states=None,
    included_zone_kinds=None,
    respect_zone_phase=False,
)

PROFILE_MORRIS_WATER_MAZE = ZoneAssayProfile(
    name="morris_water_maze",
    title="Morris Water Maze (MWM)",
    description=(
        "Morris Water Maze / Barnes Maze spatial memory profile computing target quadrant "
        "occupancy %, platform annulus crossings, and escape latency."
    ),
    allowed_access_states=None,
    included_zone_kinds=None,
    respect_zone_phase=False,
)

PROFILE_LIGHT_DARK = ZoneAssayProfile(
    name="light_dark_box",
    title="Light-Dark Box",
    description=(
        "Light-Dark emergence test profile computing light vs. dark occupancy %, "
        "light-zone entries, and latency to first light entry."
    ),
    allowed_access_states=None,
    included_zone_kinds=None,
    respect_zone_phase=False,
)

PROFILE_BARNES_MAZE = ZoneAssayProfile(
    name="barnes_maze",
    title="Barnes Maze",
    description=(
        "Barnes Maze spatial memory profile computing target escape-hole primary latency, "
        "primary errors before first target visit, total decoy errors, and target quadrant %."
    ),
    allowed_access_states=None,
    included_zone_kinds=None,
    respect_zone_phase=False,
)

PROFILE_CPP = ZoneAssayProfile(
    name="conditioned_place_preference",
    title="Conditioned Place Preference (CPP / RTPP)",
    description=(
        "Conditioned / Real-Time Place Preference profile computing paired vs. unpaired "
        "chamber dwell, neutral transit time, CPP preference score (s), and preference index."
    ),
    allowed_access_states=None,
    included_zone_kinds=None,
    respect_zone_phase=False,
)

PROFILE_WARM_SPOT = ZoneAssayProfile(
    name="warm_spot_test",
    title="Warm Spot Test (WST)",
    description=(
        "Warm Spot social space-competition profile computing heated corner occupancy, "
        "warm-spot %, entry count, and latency to first warm-spot occupation."
    ),
    allowed_access_states=None,
    included_zone_kinds=None,
    respect_zone_phase=False,
)

PROFILE_TUBE_TEST = ZoneAssayProfile(
    name="tube_test",
    title="Tube Test (Social Dominance)",
    description=(
        "Social dominance Tube Test corridor profile computing left vs. right half dwell, "
        "centerline crossings, latency to center meeting, and exit/retreat entries."
    ),
    allowed_access_states=None,
    included_zone_kinds=None,
    respect_zone_phase=False,
)

PROFILE_FPCT = ZoneAssayProfile(
    name="food_pellet_competition",
    title="Food Pellet Competition Test (FPCT)",
    description=(
        "Side-view Food Pellet Competition Test profile (eLife 103748) computing food-trough "
        "harvest latency, movable-block interaction dwell, and left/right chamber occupancy."
    ),
    allowed_access_states=None,
    included_zone_kinds=None,
    respect_zone_phase=False,
)

_ORDERED_PROFILES: tuple[ZoneAssayProfile, ...] = (
    PROFILE_GENERIC,
    PROFILE_PHASE_1,
    PROFILE_PHASE_2,
    PROFILE_OPEN_FIELD,
    PROFILE_ELEVATED_PLUS_MAZE,
    PROFILE_THREE_CHAMBER,
    PROFILE_NOVEL_OBJECT,
    PROFILE_Y_MAZE,
    PROFILE_MORRIS_WATER_MAZE,
    PROFILE_BARNES_MAZE,
    PROFILE_LIGHT_DARK,
    PROFILE_CPP,
    PROFILE_WARM_SPOT,
    PROFILE_TUBE_TEST,
    PROFILE_FPCT,
)

PROFILE_REGISTRY: dict[str, ZoneAssayProfile] = {
    profile.name: profile for profile in _ORDERED_PROFILES
}

_PROFILE_ALIASES: dict[str, str] = {
    "oft": "open_field",
    "openfield": "open_field",
    "epm": "elevated_plus_maze",
    "plus_maze": "elevated_plus_maze",
    "three_chamber": "three_chamber_social",
    "3_chamber": "three_chamber_social",
    "3chamber": "three_chamber_social",
    "nor": "novel_object_recognition",
    "novel_object": "novel_object_recognition",
    "ymaze": "y_maze",
    "t_maze": "y_maze",
    "mwm": "morris_water_maze",
    "water_maze": "morris_water_maze",
    "barnes": "barnes_maze",
    "barnes_maze": "barnes_maze",
    "light_dark": "light_dark_box",
    "ld_box": "light_dark_box",
    "cpp": "conditioned_place_preference",
    "rtpp": "conditioned_place_preference",
    "place_preference": "conditioned_place_preference",
    "wst": "warm_spot_test",
    "warm_spot": "warm_spot_test",
    "tube": "tube_test",
    "dominance_tube": "tube_test",
    "fpct": "food_pellet_competition",
    "food_competition": "food_pellet_competition",
}


def available_assay_profiles() -> list[ZoneAssayProfile]:
    return list(_ORDERED_PROFILES)


def resolve_assay_profile(profile: str | ZoneAssayProfile | None) -> ZoneAssayProfile:
    if isinstance(profile, ZoneAssayProfile):
        return profile
    raw = str(profile or "generic").strip().lower().replace("-", "_").replace(" ", "_")
    canonical = _PROFILE_ALIASES.get(raw, raw)
    return PROFILE_REGISTRY.get(canonical, PROFILE_GENERIC)


def _label_tokens(label: str) -> set[str]:
    return {
        tok for tok in re.findall(r"[a-z0-9]+", str(label or "").strip().lower()) if tok
    }


def _to_sec(frames: int, fps: float | None) -> float:
    if fps and fps > 0:
        return round(float(frames) / float(fps), 6)
    return float(frames)


def _safe_ratio(num: float, den: float) -> float | None:
    if den <= 1e-12:
        return None
    return round(float(num) / float(den), 6)


def _safe_pct(num: float, den: float) -> float | None:
    ratio = _safe_ratio(num, den)
    return round(ratio * 100.0, 4) if ratio is not None else None


def compute_assay_indices(
    result: Any,
    *,
    assay_profile: str | ZoneAssayProfile,
    fps: float | None = None,
) -> dict[str, float | int | None]:
    """Compute standardized published behavioral indices for a ``ZoneAnalysisResult``."""
    resolved = resolve_assay_profile(assay_profile)
    name = resolved.name
    occ: dict[str, int] = dict(getattr(result, "occupancy_frames", None) or {})
    entries: dict[str, int] = dict(getattr(result, "entry_counts", None) or {})
    first_entries: dict[str, int] = dict(
        getattr(result, "first_entry_frames", None) or {}
    )
    segments = list(getattr(result, "segments", None) or [])
    all_labels = sorted(set(occ) | set(entries) | set(first_entries))

    if name == "open_field":
        center_labels = [
            lbl
            for lbl in all_labels
            if {"center", "centre", "inner"} & _label_tokens(lbl)
        ]
        periph_labels = [
            lbl
            for lbl in all_labels
            if lbl not in center_labels
            and (
                {
                    "periphery",
                    "peripheral",
                    "outer",
                    "border",
                    "wall",
                    "corner",
                    "margin",
                }
                & _label_tokens(lbl)
            )
        ]
        if not periph_labels:
            periph_labels = [lbl for lbl in all_labels if lbl not in center_labels]
        c_frames = sum(occ.get(lbl, 0) for lbl in center_labels)
        p_frames = sum(occ.get(lbl, 0) for lbl in periph_labels)
        c_sec = _to_sec(c_frames, fps)
        p_sec = _to_sec(p_frames, fps)
        c_entries = sum(entries.get(lbl, 0) for lbl in center_labels)
        c_first = [
            first_entries[lbl]
            for lbl in center_labels
            if lbl in first_entries and first_entries[lbl] >= 0
        ]
        return {
            "oft_center_seconds": c_sec,
            "oft_periphery_seconds": p_sec,
            "oft_center_time_pct": _safe_pct(c_frames, c_frames + p_frames),
            "oft_thigmotaxis_index": _safe_ratio(p_frames, c_frames + p_frames),
            "oft_center_entries": int(c_entries),
            "oft_first_center_latency_s": (
                _to_sec(min(c_first), fps) if c_first else None
            ),
        }

    if name == "elevated_plus_maze":
        open_labels = [lbl for lbl in all_labels if "open" in _label_tokens(lbl)]
        closed_labels = [lbl for lbl in all_labels if "closed" in _label_tokens(lbl)]
        center_labels = [
            lbl
            for lbl in all_labels
            if lbl not in open_labels
            and lbl not in closed_labels
            and ({"center", "centre", "hub", "platform"} & _label_tokens(lbl))
        ]
        o_frames = sum(occ.get(lbl, 0) for lbl in open_labels)
        cl_frames = sum(occ.get(lbl, 0) for lbl in closed_labels)
        ct_frames = sum(occ.get(lbl, 0) for lbl in center_labels)
        o_entries = sum(entries.get(lbl, 0) for lbl in open_labels)
        cl_entries = sum(entries.get(lbl, 0) for lbl in closed_labels)
        time_ratio = _safe_ratio(o_frames, o_frames + cl_frames)
        entry_ratio = _safe_ratio(o_entries, o_entries + cl_entries)
        anxiety_idx = (
            round(1.0 - 0.5 * (time_ratio + entry_ratio), 6)
            if time_ratio is not None and entry_ratio is not None
            else None
        )
        return {
            "epm_open_arm_seconds": _to_sec(o_frames, fps),
            "epm_closed_arm_seconds": _to_sec(cl_frames, fps),
            "epm_center_seconds": _to_sec(ct_frames, fps),
            "epm_open_arm_time_pct": _safe_pct(o_frames, o_frames + cl_frames),
            "epm_open_arm_entries": int(o_entries),
            "epm_closed_arm_entries": int(cl_entries),
            "epm_open_arm_entry_pct": _safe_pct(o_entries, o_entries + cl_entries),
            "epm_anxiety_index": anxiety_idx,
        }

    if name == "novel_object_recognition":
        novel_inter = [
            lbl
            for lbl in all_labels
            if "novel" in _label_tokens(lbl)
            and ({"interaction", "ring", "sniff", "zone"} & _label_tokens(lbl))
        ]
        fam_inter = [
            lbl
            for lbl in all_labels
            if "familiar" in _label_tokens(lbl)
            and ({"interaction", "ring", "sniff", "zone"} & _label_tokens(lbl))
        ]
        novel_labels = novel_inter or [
            lbl for lbl in all_labels if "novel" in _label_tokens(lbl)
        ]
        fam_labels = fam_inter or [
            lbl for lbl in all_labels if "familiar" in _label_tokens(lbl)
        ]
        n_frames = sum(occ.get(lbl, 0) for lbl in novel_labels)
        f_frames = sum(occ.get(lbl, 0) for lbl in fam_labels)
        tot = n_frames + f_frames
        return {
            "nor_novel_seconds": _to_sec(n_frames, fps),
            "nor_familiar_seconds": _to_sec(f_frames, fps),
            "nor_total_exploration_seconds": _to_sec(tot, fps),
            "nor_discrimination_index": _safe_ratio(n_frames - f_frames, tot),
            "nor_preference_pct": _safe_pct(n_frames, tot),
            "nor_novel_entries": int(sum(entries.get(lbl, 0) for lbl in novel_labels)),
            "nor_familiar_entries": int(sum(entries.get(lbl, 0) for lbl in fam_labels)),
        }

    if name == "three_chamber_social":
        social_labels = [
            lbl
            for lbl in all_labels
            if ({"social", "stranger", "novel", "mouse"} & _label_tokens(lbl))
            and not (
                {"nonsocial", "empty", "object", "center", "centre", "door", "doorway"}
                & _label_tokens(lbl)
            )
        ]
        nonsocial_labels = [
            lbl
            for lbl in all_labels
            if ({"nonsocial", "empty", "object", "familiar"} & _label_tokens(lbl))
            and lbl not in social_labels
        ]
        left_chambers = [
            lbl
            for lbl in all_labels
            if "left" in _label_tokens(lbl)
            and not ({"door", "doorway", "cup", "interaction"} & _label_tokens(lbl))
        ]
        right_chambers = [
            lbl
            for lbl in all_labels
            if "right" in _label_tokens(lbl)
            and not ({"door", "doorway", "cup", "interaction"} & _label_tokens(lbl))
        ]
        center_chambers = [
            lbl
            for lbl in all_labels
            if ({"center", "centre", "middle"} & _label_tokens(lbl))
            and not ({"door", "doorway"} & _label_tokens(lbl))
        ]
        left_cups = [
            lbl
            for lbl in all_labels
            if "left" in _label_tokens(lbl)
            and ({"cup", "interaction", "ring", "sniff"} & _label_tokens(lbl))
        ]
        right_cups = [
            lbl
            for lbl in all_labels
            if "right" in _label_tokens(lbl)
            and ({"cup", "interaction", "ring", "sniff"} & _label_tokens(lbl))
        ]
        l_frames = sum(occ.get(lbl, 0) for lbl in left_chambers)
        r_frames = sum(occ.get(lbl, 0) for lbl in right_chambers)
        c_frames = sum(occ.get(lbl, 0) for lbl in center_chambers)
        lc_frames = sum(occ.get(lbl, 0) for lbl in left_cups)
        rc_frames = sum(occ.get(lbl, 0) for lbl in right_cups)
        if social_labels and nonsocial_labels:
            s_frames = sum(occ.get(lbl, 0) for lbl in social_labels)
            ns_frames = sum(occ.get(lbl, 0) for lbl in nonsocial_labels)
            pref_idx = _safe_ratio(s_frames - ns_frames, s_frames + ns_frames)
        elif lc_frames + rc_frames > 0:
            pref_idx = _safe_ratio(lc_frames - rc_frames, lc_frames + rc_frames)
        else:
            pref_idx = _safe_ratio(l_frames - r_frames, l_frames + r_frames)
        return {
            "social_left_chamber_seconds": _to_sec(l_frames, fps),
            "social_right_chamber_seconds": _to_sec(r_frames, fps),
            "social_center_chamber_seconds": _to_sec(c_frames, fps),
            "social_left_cup_seconds": _to_sec(lc_frames, fps),
            "social_right_cup_seconds": _to_sec(rc_frames, fps),
            "social_preference_index": pref_idx,
        }

    if name == "y_maze":
        hub_labels = {
            lbl
            for lbl in all_labels
            if {"center", "centre", "hub", "junction"} & _label_tokens(lbl)
        }
        arm_labels = {lbl for lbl in all_labels if lbl not in hub_labels}
        ordered_segs = sorted(
            (
                s
                for s in segments
                if getattr(s, "zone_label", "") in arm_labels
                or getattr(s, "zone_label", "") in hub_labels
            ),
            key=lambda s: (int(s.start_frame), int(s.end_frame)),
        )
        arm_seq: list[str] = []
        visited_hub_since_last_arm = False
        for seg in ordered_segs:
            z = str(seg.zone_label)
            if z in hub_labels:
                visited_hub_since_last_arm = True
                continue
            if not arm_seq or arm_seq[-1] != z or visited_hub_since_last_arm:
                arm_seq.append(z)
            visited_hub_since_last_arm = False
        n_entries = len(arm_seq)
        valid_triplets = max(0, n_entries - 2)
        alternations = sum(
            1
            for i in range(valid_triplets)
            if len({arm_seq[i], arm_seq[i + 1], arm_seq[i + 2]}) == 3
        )
        return {
            "ymaze_arm_entries_total": int(n_entries),
            "ymaze_valid_triplets": int(valid_triplets),
            "ymaze_alternations": int(alternations),
            "ymaze_spontaneous_alternation_pct": _safe_pct(
                alternations, valid_triplets
            ),
        }

    if name == "morris_water_maze":
        plat_labels = [
            lbl
            for lbl in all_labels
            if {"platform", "escape", "annulus", "hole"} & _label_tokens(lbl)
        ]
        target_q = [
            lbl
            for lbl in all_labels
            if lbl not in plat_labels
            and ({"target", "ne", "north_east"} & _label_tokens(lbl))
        ]
        quad_labels = [
            lbl
            for lbl in all_labels
            if lbl not in plat_labels
            and (
                {"quadrant", "quad", "ne", "nw", "se", "sw", "target", "opposite"}
                & _label_tokens(lbl)
            )
        ]
        if not target_q and quad_labels:
            target_q = [quad_labels[0]]
        tq_frames = sum(occ.get(lbl, 0) for lbl in target_q)
        all_q_frames = sum(occ.get(lbl, 0) for lbl in quad_labels)
        plat_entries = sum(entries.get(lbl, 0) for lbl in plat_labels)
        plat_first = [
            first_entries[lbl]
            for lbl in plat_labels
            if lbl in first_entries and first_entries[lbl] >= 0
        ]
        return {
            "mwm_target_quadrant_seconds": _to_sec(tq_frames, fps),
            "mwm_target_quadrant_pct": _safe_pct(tq_frames, all_q_frames),
            "mwm_platform_crossings": int(plat_entries),
            "mwm_escape_latency_s": (
                _to_sec(min(plat_first), fps) if plat_first else None
            ),
        }

    if name == "light_dark_box":
        light_labels = [
            lbl
            for lbl in all_labels
            if {"light", "bright", "lit"} & _label_tokens(lbl)
            and not ({"door", "doorway", "transition"} & _label_tokens(lbl))
        ]
        dark_labels = [
            lbl
            for lbl in all_labels
            if {"dark", "black", "covered"} & _label_tokens(lbl)
            and not ({"door", "doorway", "transition"} & _label_tokens(lbl))
        ]
        l_frames = sum(occ.get(lbl, 0) for lbl in light_labels)
        d_frames = sum(occ.get(lbl, 0) for lbl in dark_labels)
        l_entries = sum(entries.get(lbl, 0) for lbl in light_labels)
        l_first = [
            first_entries[lbl]
            for lbl in light_labels
            if lbl in first_entries and first_entries[lbl] >= 0
        ]
        return {
            "ld_light_seconds": _to_sec(l_frames, fps),
            "ld_dark_seconds": _to_sec(d_frames, fps),
            "ld_light_time_pct": _safe_pct(l_frames, l_frames + d_frames),
            "ld_light_entries": int(l_entries),
            "ld_first_light_latency_s": (
                _to_sec(min(l_first), fps) if l_first else None
            ),
        }

    return _compute_extended_assay_indices(
        name,
        all_labels=all_labels,
        occ=occ,
        entries=entries,
        first_entries=first_entries,
        segments=segments,
        fps=fps,
    )


def _compute_extended_assay_indices(
    name: str,
    *,
    all_labels: Sequence[str],
    occ: Mapping[str, int],
    entries: Mapping[str, int],
    first_entries: Mapping[str, int],
    segments: Sequence[Any],
    fps: float,
) -> dict[str, Any]:
    """Compute indices for Barnes Maze, CPP, Warm Spot Test, Tube Test, and FPCT."""
    if name == "barnes_maze":
        target_holes = [
            lbl
            for lbl in all_labels
            if ({"target", "escape", "goal"} & _label_tokens(lbl))
            and ({"hole", "escape", "box", "goal"} & _label_tokens(lbl))
            and not ({"quadrant", "quad"} & _label_tokens(lbl))
        ]
        decoy_holes = [
            lbl
            for lbl in all_labels
            if lbl not in target_holes
            and ({"hole", "decoy", "error", "false"} & _label_tokens(lbl))
            and not ({"quadrant", "quad"} & _label_tokens(lbl))
        ]
        target_quad = [
            lbl
            for lbl in all_labels
            if lbl not in target_holes
            and lbl not in decoy_holes
            and ({"target", "ne"} & _label_tokens(lbl))
            and ({"quadrant", "quad", "ne"} & _label_tokens(lbl))
        ]
        all_quads = [
            lbl
            for lbl in all_labels
            if lbl not in target_holes
            and lbl not in decoy_holes
            and (
                {"quadrant", "quad", "ne", "nw", "se", "sw", "target", "opposite"}
                & _label_tokens(lbl)
            )
        ]
        t_first = [
            first_entries[lbl]
            for lbl in target_holes
            if lbl in first_entries and first_entries[lbl] >= 0
        ]
        first_target_frame = min(t_first) if t_first else None
        decoy_set = set(decoy_holes)
        total_errors = sum(entries.get(lbl, 0) for lbl in decoy_holes)
        if first_target_frame is not None:
            primary_errors = sum(
                1
                for seg in segments
                if str(getattr(seg, "zone_label", "")) in decoy_set
                and int(getattr(seg, "start_frame", 0)) < first_target_frame
            )
        else:
            primary_errors = int(total_errors)
        t_hole_frames = sum(occ.get(lbl, 0) for lbl in target_holes)
        t_quad_frames = sum(occ.get(lbl, 0) for lbl in target_quad)
        all_quad_frames = sum(occ.get(lbl, 0) for lbl in all_quads)
        return {
            "barnes_target_hole_seconds": _to_sec(t_hole_frames, fps),
            "barnes_target_hole_entries": int(
                sum(entries.get(lbl, 0) for lbl in target_holes)
            ),
            "barnes_primary_latency_s": (
                _to_sec(first_target_frame, fps)
                if first_target_frame is not None
                else None
            ),
            "barnes_primary_errors": int(primary_errors),
            "barnes_total_errors": int(total_errors),
            "barnes_target_quadrant_pct": _safe_pct(t_quad_frames, all_quad_frames),
        }

    if name == "conditioned_place_preference":
        unpaired_labels = [
            lbl
            for lbl in all_labels
            if ({"unpaired", "saline", "vehicle", "unconditioned"} & _label_tokens(lbl))
            and not ({"door", "doorway"} & _label_tokens(lbl))
        ]
        paired_labels = [
            lbl
            for lbl in all_labels
            if lbl not in unpaired_labels
            and (
                {"paired", "drug", "conditioned", "reward", "stim"} & _label_tokens(lbl)
            )
            and not ({"door", "doorway"} & _label_tokens(lbl))
        ]
        neutral_labels = [
            lbl
            for lbl in all_labels
            if lbl not in paired_labels
            and lbl not in unpaired_labels
            and (
                {"neutral", "center", "centre", "middle", "corridor"}
                & _label_tokens(lbl)
            )
        ]
        if not paired_labels and not unpaired_labels:
            paired_labels = [
                lbl
                for lbl in all_labels
                if "left" in _label_tokens(lbl)
                and not ({"door", "doorway"} & _label_tokens(lbl))
            ]
            unpaired_labels = [
                lbl
                for lbl in all_labels
                if "right" in _label_tokens(lbl)
                and not ({"door", "doorway"} & _label_tokens(lbl))
            ]
        p_frames = sum(occ.get(lbl, 0) for lbl in paired_labels)
        u_frames = sum(occ.get(lbl, 0) for lbl in unpaired_labels)
        n_frames = sum(occ.get(lbl, 0) for lbl in neutral_labels)
        p_sec = _to_sec(p_frames, fps)
        u_sec = _to_sec(u_frames, fps)
        return {
            "cpp_paired_seconds": p_sec,
            "cpp_unpaired_seconds": u_sec,
            "cpp_neutral_seconds": _to_sec(n_frames, fps),
            "cpp_preference_score_s": round(p_sec - u_sec, 6),
            "cpp_preference_index": _safe_ratio(
                p_frames - u_frames, p_frames + u_frames
            ),
            "cpp_paired_pct": _safe_pct(p_frames, p_frames + u_frames),
            "cpp_paired_entries": int(
                sum(entries.get(lbl, 0) for lbl in paired_labels)
            ),
            "cpp_unpaired_entries": int(
                sum(entries.get(lbl, 0) for lbl in unpaired_labels)
            ),
        }

    if name == "warm_spot_test":
        warm_labels = [
            lbl
            for lbl in all_labels
            if ({"warm", "heated", "heat", "spot", "pad"} & _label_tokens(lbl))
            and not ({"approach", "ring"} & _label_tokens(lbl))
        ]
        cold_labels = [
            lbl
            for lbl in all_labels
            if lbl not in warm_labels
            and ({"cold", "floor", "arena", "box", "ice"} & _label_tokens(lbl))
        ]
        if not cold_labels:
            cold_labels = [lbl for lbl in all_labels if lbl not in warm_labels]
        w_frames = sum(occ.get(lbl, 0) for lbl in warm_labels)
        c_frames = sum(occ.get(lbl, 0) for lbl in cold_labels)
        w_first = [
            first_entries[lbl]
            for lbl in warm_labels
            if lbl in first_entries and first_entries[lbl] >= 0
        ]
        return {
            "wst_warm_spot_seconds": _to_sec(w_frames, fps),
            "wst_cold_floor_seconds": _to_sec(c_frames, fps),
            "wst_warm_spot_pct": _safe_pct(w_frames, w_frames + c_frames),
            "wst_warm_spot_entries": int(
                sum(entries.get(lbl, 0) for lbl in warm_labels)
            ),
            "wst_first_warm_spot_latency_s": (
                _to_sec(min(w_first), fps) if w_first else None
            ),
        }

    if name == "tube_test":
        center_labels = [
            lbl
            for lbl in all_labels
            if {"center", "centre", "mid", "middle", "line", "contact"}
            & _label_tokens(lbl)
        ]
        exit_labels = [
            lbl for lbl in all_labels if {"exit", "out", "retreat"} & _label_tokens(lbl)
        ]
        left_labels = [
            lbl
            for lbl in all_labels
            if lbl not in center_labels
            and lbl not in exit_labels
            and "left" in _label_tokens(lbl)
        ]
        right_labels = [
            lbl
            for lbl in all_labels
            if lbl not in center_labels
            and lbl not in exit_labels
            and "right" in _label_tokens(lbl)
        ]
        c_first = [
            first_entries[lbl]
            for lbl in center_labels
            if lbl in first_entries and first_entries[lbl] >= 0
        ]
        return {
            "tube_left_half_seconds": _to_sec(
                sum(occ.get(lbl, 0) for lbl in left_labels), fps
            ),
            "tube_right_half_seconds": _to_sec(
                sum(occ.get(lbl, 0) for lbl in right_labels), fps
            ),
            "tube_center_seconds": _to_sec(
                sum(occ.get(lbl, 0) for lbl in center_labels), fps
            ),
            "tube_center_crossings": int(
                sum(entries.get(lbl, 0) for lbl in center_labels)
            ),
            "tube_first_center_latency_s": (
                _to_sec(min(c_first), fps) if c_first else None
            ),
            "tube_exit_entries": int(sum(entries.get(lbl, 0) for lbl in exit_labels)),
        }

    if name == "food_pellet_competition":
        trough_labels = [
            lbl
            for lbl in all_labels
            if {"trough", "pellet", "food", "reward"} & _label_tokens(lbl)
        ]
        block_labels = [
            lbl
            for lbl in all_labels
            if lbl not in trough_labels
            and (
                {"block", "obstacle", "track", "divider", "barrier"}
                & _label_tokens(lbl)
            )
        ]
        left_labels = [
            lbl
            for lbl in all_labels
            if lbl not in trough_labels
            and lbl not in block_labels
            and "left" in _label_tokens(lbl)
            and not ({"entry", "gate", "door"} & _label_tokens(lbl))
        ]
        right_labels = [
            lbl
            for lbl in all_labels
            if lbl not in trough_labels
            and lbl not in block_labels
            and "right" in _label_tokens(lbl)
            and not ({"entry", "gate", "door"} & _label_tokens(lbl))
        ]
        t_first = [
            first_entries[lbl]
            for lbl in trough_labels
            if lbl in first_entries and first_entries[lbl] >= 0
        ]
        return {
            "fpct_trough_seconds": _to_sec(
                sum(occ.get(lbl, 0) for lbl in trough_labels), fps
            ),
            "fpct_trough_entries": int(
                sum(entries.get(lbl, 0) for lbl in trough_labels)
            ),
            "fpct_first_trough_latency_s": (
                _to_sec(min(t_first), fps) if t_first else None
            ),
            "fpct_block_zone_seconds": _to_sec(
                sum(occ.get(lbl, 0) for lbl in block_labels), fps
            ),
            "fpct_left_chamber_seconds": _to_sec(
                sum(occ.get(lbl, 0) for lbl in left_labels), fps
            ),
            "fpct_right_chamber_seconds": _to_sec(
                sum(occ.get(lbl, 0) for lbl in right_labels), fps
            ),
        }

    return {}


def filter_zone_specs_by_assay_profile(
    zone_specs: Sequence[ZoneShapeSpec],
    profile: str | ZoneAssayProfile | None = None,
) -> list[ZoneShapeSpec]:
    resolved = resolve_assay_profile(profile)
    return resolved.filter_zone_specs(zone_specs)


def compute_nor_nose_oriented_exploration(
    nose_xy: Sequence[tuple[float, float] | None],
    body_xy: Sequence[tuple[float, float] | None],
    *,
    novel_center_xy: tuple[float, float],
    familiar_center_xy: tuple[float, float],
    object_radius: float,
    interaction_radius: float,
    max_bearing_deg: float = 45.0,
    exclude_climbing: bool = True,
    fps: float = 30.0,
) -> dict[str, Any]:
    """Compute NOR nose-oriented exploration & Discrimination Index excluding object climbing.

    A frame counts as genuine object exploration when:
    1. Nose lies within ``interaction_radius`` of the object center,
    2. Head-to-object bearing angle ``|theta| <= max_bearing_deg`` (vector ``body -> nose``
       aligned with vector ``nose -> object_center``), and
    3. If ``exclude_climbing`` is True, the animal's body center is NOT inside ``object_radius``.
    """
    import math

    n = min(len(nose_xy), len(body_xy))
    r_obj = max(0.0, float(object_radius))
    r_int = max(r_obj, float(interaction_radius))
    cos_thr = math.cos(math.radians(max(0.0, min(180.0, float(max_bearing_deg)))))
    fps_val = float(fps) if float(fps) > 0.0 else 30.0

    novel_frames: list[int] = []
    familiar_frames: list[int] = []
    climbing_excluded = 0

    def _is_oriented(
        nx: float, ny: float, bx: float, by: float, ox: float, oy: float
    ) -> tuple[bool, bool]:
        d_body = math.hypot(bx - ox, by - oy)
        if exclude_climbing and d_body <= r_obj:
            return False, True
        d_nose = math.hypot(nx - ox, ny - oy)
        if d_nose > r_int:
            return False, False
        hx, hy = nx - bx, ny - by
        h_norm = math.hypot(hx, hy)
        tx, ty = ox - nx, oy - ny
        t_norm = math.hypot(tx, ty)
        if h_norm <= 1e-6:
            return False, False
        if t_norm <= 1e-6:
            # Nose directly touching object center
            return True, False
        cos_ang = (hx * tx + hy * ty) / (h_norm * t_norm)
        return cos_ang >= cos_thr, False

    nov_x, nov_y = float(novel_center_xy[0]), float(novel_center_xy[1])
    fam_x, fam_y = float(familiar_center_xy[0]), float(familiar_center_xy[1])

    for i in range(n):
        n_pt = nose_xy[i]
        b_pt = body_xy[i]
        if n_pt is None or b_pt is None:
            continue
        nx, ny = float(n_pt[0]), float(n_pt[1])
        bx, by = float(b_pt[0]), float(b_pt[1])
        if not (
            math.isfinite(nx)
            and math.isfinite(ny)
            and math.isfinite(bx)
            and math.isfinite(by)
        ):
            continue
        ok_n, climb_n = _is_oriented(nx, ny, bx, by, nov_x, nov_y)
        ok_f, climb_f = _is_oriented(nx, ny, bx, by, fam_x, fam_y)
        if climb_n or climb_f:
            climbing_excluded += 1
        if ok_n and not ok_f:
            novel_frames.append(i)
        elif ok_f and not ok_n:
            familiar_frames.append(i)
        elif ok_n and ok_f:
            # Tie-break by closer object
            if math.hypot(nx - nov_x, ny - nov_y) <= math.hypot(nx - fam_x, ny - fam_y):
                novel_frames.append(i)
            else:
                familiar_frames.append(i)

    n_cnt = len(novel_frames)
    f_cnt = len(familiar_frames)
    tot = n_cnt + f_cnt
    return {
        "nor_oriented_novel_seconds": _to_sec(n_cnt, fps_val),
        "nor_oriented_familiar_seconds": _to_sec(f_cnt, fps_val),
        "nor_oriented_total_seconds": _to_sec(tot, fps_val),
        "nor_oriented_discrimination_index": _safe_ratio(n_cnt - f_cnt, tot),
        "nor_oriented_preference_pct": _safe_pct(n_cnt, tot),
        "nor_excluded_climbing_frames": int(climbing_excluded),
        "novel_exploration_frames": novel_frames,
        "familiar_exploration_frames": familiar_frames,
    }


def compute_mwm_gallagher_proximity(
    positions_xy: Sequence[tuple[float, float] | None],
    *,
    platform_center_xy: tuple[float, float],
    fps: float = 30.0,
    px_per_cm: float | None = None,
) -> dict[str, Any]:
    """Compute Morris Water Maze Gallagher mean proximity and cumulative search error (CSE)."""
    import math

    px, py = float(platform_center_xy[0]), float(platform_center_xy[1])
    fps_val = float(fps) if float(fps) > 0.0 else 30.0
    scale = (
        1.0 / float(px_per_cm)
        if (px_per_cm is not None and float(px_per_cm) > 0.0)
        else 1.0
    )
    unit = "cm" if (px_per_cm is not None and float(px_per_cm) > 0.0) else "px"
    dists: list[float] = []
    for pt in positions_xy:
        if pt is None:
            continue
        x, y = float(pt[0]), float(pt[1])
        if math.isfinite(x) and math.isfinite(y):
            dists.append(math.hypot(x - px, y - py) * scale)
    if not dists:
        return {
            "unit": unit,
            "frames_evaluated": 0,
            "mwm_gallagher_mean_proximity": None,
            "mwm_min_distance_to_platform": None,
            "mwm_cumulative_search_error": None,
        }
    dt = 1.0 / fps_val
    mean_prox = sum(dists) / float(len(dists))
    cse = sum(dists) * dt
    return {
        "unit": unit,
        "frames_evaluated": len(dists),
        "mwm_gallagher_mean_proximity": round(mean_prox, 4),
        "mwm_min_distance_to_platform": round(min(dists), 4),
        "mwm_cumulative_search_error": round(cse, 4),
    }


def compute_epm_head_dip_and_sap(
    nose_xy: Sequence[tuple[float, float] | None],
    body_xy: Sequence[tuple[float, float] | None],
    *,
    open_arm_polygons: Sequence[Any],
    center_polygons: Sequence[Any] = (),
    body_elongation: Sequence[float] | None = None,
    sap_elongation_threshold: float = 1.65,
    sap_max_speed_px_per_frame: float = 3.0,
    min_bout_frames: int = 2,
    fps: float = 30.0,
) -> dict[str, Any]:
    """Compute EPM head-dips (nose over open-arm edge while body inside open arm) and stretch-attend bouts."""
    import math
    from shapely.geometry import Point

    n = min(len(nose_xy), len(body_xy))
    fps_val = float(fps) if float(fps) > 0.0 else 30.0
    head_dip_frames: list[int] = []
    sap_frames: list[int] = []

    def _in_open_arms(x: float, y: float) -> bool:
        pt = Point(x, y)
        return any(poly.covers(pt) for poly in open_arm_polygons)

    def _in_center(x: float, y: float) -> bool:
        if not center_polygons:
            return False
        pt = Point(x, y)
        return any(poly.covers(pt) for poly in center_polygons)

    prev_body: tuple[float, float] | None = None
    for i in range(n):
        n_pt = nose_xy[i]
        b_pt = body_xy[i]
        if n_pt is None or b_pt is None:
            prev_body = None
            continue
        nx, ny = float(n_pt[0]), float(n_pt[1])
        bx, by = float(b_pt[0]), float(b_pt[1])
        if not (
            math.isfinite(nx)
            and math.isfinite(ny)
            and math.isfinite(bx)
            and math.isfinite(by)
        ):
            prev_body = None
            continue
        body_in_open = _in_open_arms(bx, by)
        nose_in_open = _in_open_arms(nx, ny)
        # Head-dip: body inside open arm while nose leans outside open-arm edge
        # (excluding normal returns where the nose enters the center hub).
        if body_in_open and not nose_in_open and not _in_center(nx, ny):
            head_dip_frames.append(i)

        # Stretch-attend posture (SAP): elongated posture at low locomotor speed
        spd = (
            math.hypot(bx - prev_body[0], by - prev_body[1])
            if prev_body is not None
            else 0.0
        )
        elong = (
            float(body_elongation[i])
            if (body_elongation is not None and i < len(body_elongation))
            else 0.0
        )
        if elong >= float(sap_elongation_threshold) and spd <= float(
            sap_max_speed_px_per_frame
        ):
            sap_frames.append(i)
        prev_body = (bx, by)

    def _count_bouts(frame_list: list[int]) -> int:
        if not frame_list:
            return 0
        min_f = max(1, int(min_bout_frames))
        bouts = 0
        run = 1
        for prev_f, cur_f in zip(frame_list[:-1], frame_list[1:]):
            if cur_f - prev_f <= 2:
                run += 1
            else:
                if run >= min_f:
                    bouts += 1
                run = 1
        if run >= min_f:
            bouts += 1
        return bouts

    return {
        "epm_head_dip_frames": len(head_dip_frames),
        "epm_head_dip_bouts": _count_bouts(head_dip_frames),
        "epm_head_dip_seconds": _to_sec(len(head_dip_frames), fps_val),
        "epm_sap_frames": len(sap_frames),
        "epm_sap_bouts": _count_bouts(sap_frames),
        "epm_sap_seconds": _to_sec(len(sap_frames), fps_val),
    }
