"""Tests for eLife 103748 & RodentFlow-inspired statistics, dominance, zone, calibration, and pose features."""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from annolid.annotation.pose_interop.model import (
    PoseDataset,
    PoseFrame,
    PoseInstance,
    PosePoint,
)
from annolid.annotation.pose_schema import (
    get_pose_schema_preset,
    list_pose_schema_presets,
)
from annolid.behavior import stats as bstats
from annolid.behavior.social_hierarchy import (
    DirectedInteraction,
    analyze_multi_assay_hierarchy_stability,
    analyze_social_hierarchy,
    audit_competition_confounds,
    extract_directed_social_interactions_from_pose,
    load_assay_rankings_csv,
    render_rank_stability_heatmap_svg,
)
from annolid.core.agent.config import ToolsConfig
from annolid.core.agent.tools.analytics_reporting import AnnolidSocialHierarchyTool
from annolid.core.agent.tools.policy import resolve_allowed_tools
from annolid.engine.cli import main as annolid_cli_main
from annolid.gui.widgets.zone_presets import (
    available_arena_layout_presets,
    generate_arena_layout_preset,
)
from annolid.postprocessing.pose_kinematics import analyze_animal_object_interactions
from annolid.postprocessing.spatial_calibration import PlanarCalibration
from annolid.postprocessing.zone_analysis_engine import (
    GenericZoneEngine,
    analyze_contested_zones,
    compute_multi_keypoint_entry_events,
)
from annolid.postprocessing.zone_assay_profiles import (
    available_assay_profiles,
    resolve_assay_profile,
)
from annolid.postprocessing.zone_schema import (
    ZoneShapeSpec,
    build_zone_shape,
    load_zone_shapes,
)
from annolid.services.perception_router import (
    QUADRANT_Q1,
    QUADRANT_Q4,
    PerceptionTaskSpec,
    recommend_perception_representation,
)


def test_pure_numpy_stats_one_sample_binomial_rank_posthoc_and_mixed_anova(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify new stats engine functions work accurately without SciPy."""
    monkeypatch.setattr(bstats, "_scipy_stats", None)

    # One-sample t & Wilcoxon vs chance 0.0 (e.g. NOR DI or CPP preference)
    vals = [0.22, 0.35, 0.41, 0.18, 0.48, 0.29, 0.33]
    t_stat, p_t, mean_diff, cohens_d = bstats.one_sample_t_test(vals, popmean=0.0)
    assert t_stat > 5.0
    assert p_t < 0.005
    assert mean_diff == pytest.approx(float(np.mean(vals)), rel=1e-6)
    assert cohens_d > 2.0

    w_stat, p_w = bstats.one_sample_wilcoxon_exact(vals, popmean=0.0)
    assert w_stat == 0.0
    assert p_w < 0.02

    # Exact two-sided binomial (stranger streak 4/4 vs chance 0.5 -> p = 2/16 = 0.125; 8/8 -> 2/256)
    assert bstats.binomial_test_exact(4, 4, 0.5) == pytest.approx(0.125, abs=1e-9)
    assert bstats.binomial_test_exact(8, 8, 0.5) == pytest.approx(2.0 / 256.0, abs=1e-9)
    assert bstats.binomial_test_exact(5, 10, 0.5) == pytest.approx(1.0, abs=1e-9)

    # Spearman rho, Kendall tau-b, Kendall W
    rho, p_rho = bstats.spearman_rho([1, 2, 3, 4, 5, 6], [1, 2, 4, 3, 5, 6])
    assert rho > 0.9
    assert p_rho < 0.02
    tau, p_tau = bstats.kendall_tau_b([1, 2, 3, 4, 5, 6], [1, 2, 4, 3, 5, 6])
    assert tau > 0.8
    assert p_tau < 0.05
    w_val, w_chi2, w_p = bstats.kendall_w([[1, 2, 3, 4], [1, 2, 3, 4], [1, 2, 4, 3]])
    assert w_val > 0.9
    assert w_chi2 > 8.0
    assert w_p < 0.05

    # Tukey-Kramer HSD & Dunn post-hoc on 3 separated groups
    g1 = np.array([1.0, 1.3, 1.5, 1.2, 1.6])
    g2 = np.array([3.1, 3.3, 2.9, 3.5, 3.0])
    g3 = np.array([5.4, 5.8, 5.2, 5.6, 5.9])
    tk = bstats.tukey_kramer_posthoc([g1, g2, g3], ["WT", "Het", "KO"])
    assert len(tk) == 3
    assert all(row.p_adj < 0.001 for row in tk)
    assert tk[0].group_a == "WT" and tk[0].group_b == "Het"

    dn = bstats.dunn_posthoc([g1, g2, g3], ["WT", "Het", "KO"], p_adjust="holm")
    assert len(dn) == 3
    assert dn[1].group_a == "WT" and dn[1].group_b == "KO"
    assert dn[1].p_adj < 0.01

    # Mixed ANOVA with Greenhouse-Geisser correction (2 groups x 3 days)
    rng = np.random.default_rng(11)
    y_vals, sids, grps, days = [], [], [], []
    for g_idx, grp in enumerate(["Control", "Treated"]):
        for s_idx in range(6):
            sid = f"{grp}_{s_idx}"
            subj_off = float(rng.normal(0.0, 0.25))
            for d_idx, day in enumerate(["Day1", "Day2", "Day3"]):
                y_vals.append(
                    5.0
                    + subj_off
                    + 2.5 * g_idx
                    + 1.8 * d_idx
                    + 1.5 * g_idx * d_idx
                    + float(rng.normal(0.0, 0.15))
                )
                sids.append(sid)
                grps.append(grp)
                days.append(day)
    ma = bstats.mixed_anova_gg(y_vals, sids, grps, days)
    assert ma.n_subjects == 12
    assert ma.p_between < 0.001
    assert ma.p_within_gg < 0.001
    assert ma.p_interaction_gg < 0.001
    assert 0.5 <= ma.gg_epsilon <= 1.0
    assert ma.to_dict()["between"]["df_num"] == 1


def test_social_hierarchy_steepness_transitivity_stability_confounds_and_tool(
    tmp_path: Path,
) -> None:
    """Validate steepness, t_tri, Elo stability, multi-assay concordance, confounds, CLI, and Bot tool."""
    # Strictly linear 3-mouse hierarchy: M1 > M2 > M3
    events = [
        DirectedInteraction("M1", "M2", timestamp_s=1.0, behavior="push"),
        DirectedInteraction("M1", "M3", timestamp_s=2.0, behavior="push"),
        DirectedInteraction("M2", "M3", timestamp_s=3.0, behavior="push"),
        DirectedInteraction("M1", "M2", timestamp_s=4.0, behavior="push"),
        DirectedInteraction("M1", "M3", timestamp_s=5.0, behavior="push"),
        DirectedInteraction("M2", "M3", timestamp_s=6.0, behavior="push"),
    ]
    rep = analyze_social_hierarchy(events)
    assert rep.steepness > 0.7
    assert rep.triangle_transitivity == pytest.approx(1.0, abs=1e-6)
    assert rep.elo_stability > 0.9
    d = rep.to_dict()
    assert d["steepness"] == pytest.approx(rep.steepness, abs=1e-5)
    assert d["triangle_transitivity"] == pytest.approx(1.0, abs=1e-5)

    # Reversing dominance sequence has strictly lower Elo stability
    unstable = analyze_social_hierarchy(
        [
            DirectedInteraction("M1", "M2", timestamp_s=1.0),
            DirectedInteraction("M2", "M1", timestamp_s=2.0),
            DirectedInteraction("M2", "M1", timestamp_s=3.0),
            DirectedInteraction("M1", "M2", timestamp_s=4.0),
            DirectedInteraction("M1", "M2", timestamp_s=5.0),
            DirectedInteraction("M2", "M1", timestamp_s=6.0),
        ]
    )
    assert unstable.elo_stability < rep.elo_stability

    # Cyclic triad M1 > M2 > M3 > M1 -> t_tri = -3.0 clamped to -1.0
    cyclic = analyze_social_hierarchy(
        [
            DirectedInteraction("M1", "M2", timestamp_s=1.0),
            DirectedInteraction("M2", "M3", timestamp_s=2.0),
            DirectedInteraction("M3", "M1", timestamp_s=3.0),
        ]
    )
    assert cyclic.triangle_transitivity == pytest.approx(-1.0, abs=1e-6)

    # Multi-assay rank stability CSV (wide format: FPCT, Tube Test, WST)
    stab_csv = tmp_path / "triad_ranks.csv"
    stab_csv.write_text(
        "subject,fpct,tube_test,wst\nM1,1,1,1\nM2,2,2,3\nM3,3,3,2\n",
        encoding="utf-8",
    )
    loaded = load_assay_rankings_csv(stab_csv)
    stab = analyze_multi_assay_hierarchy_stability(
        loaded, assay_order=["fpct", "tube_test", "wst"]
    )
    assert stab.kendall_w > 0.7
    assert stab.total_rank_flips == 2
    assert stab.subject_rows[0].subject == "M1"
    assert stab.subject_rows[0].fully_congruent is True
    svg = render_rank_stability_heatmap_svg(stab)
    assert "<svg" in svg and "Rank Stability Heatmap" in svg and "M1" in svg

    # Competition confound audit (side bias, opponent hesitation, stranger 4-0 streaks)
    audit = audit_competition_confounds(
        left_entry_wins=9,
        total_side_trials=10,
        winner_training_latencies_s=[4.1, 4.3, 3.9, 4.0, 4.2],
        loser_training_latencies_s=[4.0, 4.2, 4.1, 3.8, 4.3],
        solo_training_latencies_s=[4.0, 4.2, 3.9, 4.1, 4.3],
        competition_latencies_s=[7.5, 8.0, 6.9, 7.8, 8.2],
        subject_weights_g={"M1": 25.0, "M2": 24.8, "M3": 25.1, "M4": 24.9},
        subject_ranks={"M1": 1, "M2": 2, "M3": 3, "M4": 4},
        stranger_win_loss_counts={"A1": (4, 0), "B3": (0, 4), "A2": (2, 2)},
    )
    assert audit.side_bias_p_value is not None and audit.side_bias_p_value < 0.05
    assert (
        audit.training_baseline_paired_p is not None
        and audit.training_baseline_paired_p > 0.2
    )
    assert (
        audit.opponent_presence_latency_delta_s is not None
        and audit.opponent_presence_latency_delta_s > 2.5
    )
    assert (
        audit.opponent_presence_paired_p is not None
        and audit.opponent_presence_paired_p < 0.005
    )
    assert audit.stranger_extreme_streak_count == 2
    assert len(audit.warnings) >= 2

    # CLI & Annolid Bot tool integration
    inter_csv = tmp_path / "interactions.csv"
    inter_csv.write_text(
        "winner,loser,timestamp_s,behavior\n"
        "M1,M2,1.0,push\n"
        "M1,M3,2.0,push\n"
        "M2,M3,3.0,push\n",
        encoding="utf-8",
    )
    out_cli = tmp_path / "cli_out"
    rc = annolid_cli_main(
        [
            "social-hierarchy",
            str(inter_csv),
            "--stability-csv",
            str(stab_csv),
            "--output-dir",
            str(out_cli),
            "--json",
        ]
    )
    assert rc == 0
    assert (out_cli / "social_hierarchy_report.json").is_file()
    assert (out_cli / "social_hierarchy_stability.json").is_file()
    assert (out_cli / "social_hierarchy_stability_heatmap.svg").is_file()

    tool = AnnolidSocialHierarchyTool(allowed_dir=tmp_path)
    out_tool = tmp_path / "tool_out"
    raw = asyncio.run(
        tool.execute(
            interactions_csv=str(inter_csv),
            stability_csv=str(stab_csv),
            output_dir=str(out_tool),
        )
    )
    parsed = json.loads(raw)
    assert parsed["ok"] is True
    assert parsed["hierarchy"]["triangle_transitivity"] == pytest.approx(1.0)
    assert parsed["stability"]["total_rank_flips"] == 2
    policy = resolve_allowed_tools(
        all_tool_names=["annolid_social_hierarchy"],
        tools_cfg=ToolsConfig(profile="analysis"),
        provider="openai",
        model="gpt-4o",
    )
    assert "annolid_social_hierarchy" in policy.allowed_tools


def test_pose_dominance_and_animal_object_interactions() -> None:
    """Test pose-heading push/retreat/barrier-sniff and movable-block interaction kinematics."""
    # Construct 12-frame side-view FPCT / Tube scenario:
    # - Frames 0-4: Mouse A (facing right, +x) pushes movable block rightward (+x); Mouse B (facing left, -x) backs up rightward (+x, backward relative to own heading!)
    # - Frames 6-10: Block stationary at x=200; Mouse A nose at x=188 oriented right -> barrier_sniff
    frames = []
    obj_positions: dict[int, tuple[float, float]] = {}
    for f in range(5):
        ax = 100.0 + f * 15.0
        bx = 160.0 + f * 15.0
        ox = 128.0 + f * 15.0
        obj_positions[f] = (ox, 50.0)
        frames.append(
            PoseFrame(
                frame_index=f,
                instances=[
                    PoseInstance(
                        instance_name="mouse_A",
                        keypoints={
                            "tail_base": PosePoint(
                                ax - 20.0, 50.0, score=0.95, visibility=2
                            ),
                            "nose": PosePoint(
                                ax + 15.0, 50.0, score=0.95, visibility=2
                            ),
                            "near_forepaw": PosePoint(
                                ax + 12.0, 54.0, score=0.95, visibility=2
                            ),
                        },
                    ),
                    PoseInstance(
                        instance_name="mouse_B",
                        keypoints={
                            "tail_base": PosePoint(
                                bx + 20.0, 50.0, score=0.95, visibility=2
                            ),
                            "nose": PosePoint(
                                bx - 15.0, 50.0, score=0.95, visibility=2
                            ),
                            "near_forepaw": PosePoint(
                                bx - 12.0, 54.0, score=0.95, visibility=2
                            ),
                        },
                    ),
                ],
            )
        )
    for f in range(6, 11):
        obj_positions[f] = (200.0, 50.0)
        frames.append(
            PoseFrame(
                frame_index=f,
                instances=[
                    PoseInstance(
                        instance_name="mouse_A",
                        keypoints={
                            "tail_base": PosePoint(
                                155.0, 50.0, score=0.95, visibility=2
                            ),
                            "nose": PosePoint(188.0, 50.0, score=0.95, visibility=2),
                            "near_forepaw": PosePoint(
                                182.0, 55.0, score=0.95, visibility=2
                            ),
                        },
                    ),
                    PoseInstance(
                        instance_name="mouse_B",
                        keypoints={
                            "tail_base": PosePoint(
                                245.0, 50.0, score=0.95, visibility=2
                            ),
                            "nose": PosePoint(212.0, 50.0, score=0.95, visibility=2),
                            "near_forepaw": PosePoint(
                                218.0, 55.0, score=0.95, visibility=2
                            ),
                        },
                    ),
                ],
            )
        )
    ds = PoseDataset(keypoints=("tail_base", "nose", "near_forepaw"), frames=frames)

    pose_events = extract_directed_social_interactions_from_pose(
        ds, fps=10.0, contact_distance=60.0, speed_threshold=40.0, min_bout_frames=3
    )
    behs = {(ev.winner, ev.loser, ev.behavior) for ev in pose_events}
    assert ("mouse_A", "mouse_B", "push") in behs
    assert ("mouse_A", "mouse_B", "barrier_sniff") in behs

    obj_rows = {
        r.instance: r
        for r in analyze_animal_object_interactions(
            ds,
            obj_positions,
            object_name="movable_block",
            fps=10.0,
            contact_threshold_px=35.0,
            push_speed_threshold_px_s=50.0,
            min_bout_frames=2,
        )
    }
    assert obj_rows["mouse_A"].active_push_frames >= 3
    assert obj_rows["mouse_A"].active_push_bouts >= 1
    assert obj_rows["mouse_A"].barrier_sniff_frames >= 4
    assert obj_rows["mouse_B"].passive_recoil_frames >= 3

    # Single-frame reflection glint during stationary barrier sniffing (f=8)
    # should create a large raw velocity spike that smooth_object_window=5 suppresses,
    # while a disconnected later run (f=20..22) must not bleed across the frame gap.
    noisy_obj = dict(obj_positions)
    noisy_obj[8] = (232.0, 50.0)
    for gap_f in (20, 21, 22):
        noisy_obj[gap_f] = (450.0, 50.0)
    raw_noisy = {
        r.instance: r
        for r in analyze_animal_object_interactions(
            ds,
            noisy_obj,
            object_name="movable_block",
            fps=10.0,
            contact_threshold_px=35.0,
            push_speed_threshold_px_s=50.0,
            min_bout_frames=2,
            smooth_object_window=1,
        )
    }
    smooth_noisy = {
        r.instance: r
        for r in analyze_animal_object_interactions(
            ds,
            noisy_obj,
            object_name="movable_block",
            fps=10.0,
            contact_threshold_px=35.0,
            push_speed_threshold_px_s=50.0,
            min_bout_frames=2,
            smooth_object_window=5,
        )
    }
    assert raw_noisy["mouse_A"].max_object_speed_px_s >= 300.0
    assert smooth_noisy["mouse_A"].max_object_speed_px_s <= 160.0
    assert smooth_noisy["mouse_A"].barrier_sniff_frames >= 4
    assert smooth_noisy["mouse_A"].mean_distance_px < 25.0


def test_new_zone_presets_profiles_contested_zones_and_all_paws_entry() -> None:
    """Validate Barnes, CPP, WST, Tube, FPCT presets/profiles, contested displacements, and 4-paw gating."""
    preset_keys = {p["key"] for p in available_arena_layout_presets()}
    profile_names = {p.name for p in available_assay_profiles()}
    for key in (
        "barnes_maze",
        "conditioned_place_preference",
        "warm_spot_test",
        "tube_test",
        "food_pellet_competition",
    ):
        assert key in preset_keys
        assert key in profile_names
        shapes = generate_arena_layout_preset(key, 640, 480)
        assert len(shapes) >= 3

    assert resolve_assay_profile("cpp").name == "conditioned_place_preference"
    assert resolve_assay_profile("wst").name == "warm_spot_test"
    assert resolve_assay_profile("fpct").name == "food_pellet_competition"
    assert resolve_assay_profile("barnes").name == "barnes_maze"

    def _rect_zone(
        label: str, x1: float, y1: float, x2: float, y2: float, kind: str
    ) -> ZoneShapeSpec:
        return load_zone_shapes(
            {
                "shapes": [
                    build_zone_shape(
                        label,
                        [[x1, y1], [x2, y2]],
                        shape_type="rectangle",
                        zone_kind=kind,
                    )
                ]
            }
        )[0]

    # Test Barnes Maze primary errors & latency
    barnes_specs = [
        _rect_zone("decoy_hole_01", 0, 0, 20, 20, "interaction_zone"),
        _rect_zone("target_escape_hole", 80, 0, 100, 20, "interaction_zone"),
    ]
    barnes_df = pd.DataFrame(
        {
            "frame_number": [0, 1, 2, 3, 4, 5],
            "instance_name": ["m1"] * 6,
            "cx": [10, 10, 50, 90, 90, 10],
            "cy": [10, 10, 10, 10, 10, 10],
        }
    )
    b_res = GenericZoneEngine(
        barnes_specs, fps=10.0, assay_profile="barnes_maze"
    ).analyze_instance(barnes_df, "m1")
    assert b_res.assay_indices["barnes_primary_latency_s"] == pytest.approx(0.3)
    assert b_res.assay_indices["barnes_primary_errors"] == 1
    assert b_res.assay_indices["barnes_total_errors"] == 2

    # Test CPP preference index
    cpp_specs = [
        _rect_zone("paired_chamber", 0, 0, 40, 50, "chamber"),
        _rect_zone("unpaired_chamber", 60, 0, 100, 50, "chamber"),
    ]
    cpp_df = pd.DataFrame(
        {
            "frame_number": [0, 1, 2, 3],
            "instance_name": ["m1"] * 4,
            "cx": [20, 20, 20, 80],
            "cy": [25, 25, 25, 25],
        }
    )
    c_res = GenericZoneEngine(
        cpp_specs, fps=10.0, assay_profile="cpp"
    ).analyze_instance(cpp_df, "m1")
    assert c_res.assay_indices["cpp_preference_index"] == pytest.approx(0.5)
    assert c_res.assay_indices["cpp_paired_pct"] == pytest.approx(75.0)

    # Test Warm Spot Test contested-zone displacement (m1 displaces m2 on warm_spot)
    wst_specs = [
        _rect_zone("warm_spot", 80, 0, 100, 20, "interaction_zone"),
    ]
    rows_wst = []
    for f in range(10):
        # m2 starts on warm_spot (f=0..3), leaves at f=4; m1 enters at f=2 and stays through f=9
        rows_wst.append(
            {
                "frame_number": f,
                "instance_name": "m1",
                "cx": 90.0 if f >= 2 else 20.0,
                "cy": 10.0,
            }
        )
        rows_wst.append(
            {
                "frame_number": f,
                "instance_name": "m2",
                "cx": 90.0 if f <= 3 else 20.0,
                "cy": 10.0,
            }
        )
    contested = analyze_contested_zones(
        pd.DataFrame(rows_wst), wst_specs, target_zones=["warm_spot"], fps=10.0
    )
    assert len(contested["displacements"]) == 1
    disp = contested["displacements"][0]
    assert disp.winner == "m1" and disp.loser == "m2" and disp.frame_number == 4
    by_inst = {s.instance_name: s for s in contested["summaries"]}
    assert by_inst["m1"].solo_frames == 6
    assert by_inst["m1"].contested_frames == 2
    assert by_inst["m1"].displacements_won == 1
    assert by_inst["m2"].displacements_lost == 1

    # Test anatomical all_paws_inside entry gating (eLife 103748 Fig 1—fig supp 4)
    chamber_spec = [
        _rect_zone("left_chamber", 50, 0, 150, 100, "chamber"),
    ]
    # Frame 0: only forepaws inside (x=55), hindpaws still outside (x=40)
    # Frame 1: all 4 paws inside (x>=52) -> first_entry_frame must be 1!
    paw_ds = PoseDataset(
        keypoints=("near_forepaw", "far_forepaw", "near_hindpaw", "far_hindpaw"),
        frames=[
            PoseFrame(
                frame_index=0,
                instances=[
                    PoseInstance(
                        instance_name="mouse_1",
                        keypoints={
                            "near_forepaw": PosePoint(
                                55.0, 50.0, score=0.9, visibility=2
                            ),
                            "far_forepaw": PosePoint(
                                55.0, 52.0, score=0.9, visibility=2
                            ),
                            "near_hindpaw": PosePoint(
                                40.0, 50.0, score=0.9, visibility=2
                            ),
                            "far_hindpaw": PosePoint(
                                42.0, 52.0, score=0.9, visibility=2
                            ),
                        },
                    )
                ],
            ),
            PoseFrame(
                frame_index=1,
                instances=[
                    PoseInstance(
                        instance_name="mouse_1",
                        keypoints={
                            "near_forepaw": PosePoint(
                                68.0, 50.0, score=0.9, visibility=2
                            ),
                            "far_forepaw": PosePoint(
                                68.0, 52.0, score=0.9, visibility=2
                            ),
                            "near_hindpaw": PosePoint(
                                53.0, 50.0, score=0.9, visibility=2
                            ),
                            "far_hindpaw": PosePoint(
                                54.0, 52.0, score=0.9, visibility=2
                            ),
                        },
                    )
                ],
            ),
        ],
    )
    entries = compute_multi_keypoint_entry_events(
        paw_ds, chamber_spec, entry_rule="all_paws_inside", fps=10.0
    )
    assert entries["mouse_1"]["left_chamber"]["first_entry_frame"] == 1
    assert entries["mouse_1"]["left_chamber"]["first_entry_seconds"] == pytest.approx(
        0.1
    )


def test_circle_calibration_pose_schemas_and_router_context(tmp_path: Path) -> None:
    """Validate circle diameter/rim calibration, new mouse pose presets, and perception router cues."""
    # Circle calibration from center + radius + diameter (e.g. 120 cm Barnes Maze / MWM)
    cal = PlanarCalibration.from_circle_diameter((300.0, 240.0), 120.0, 120.0)
    wx, wy = cal.pixel_to_world(300.0, 240.0)
    assert wx == pytest.approx(0.0, abs=1e-6)
    assert wy == pytest.approx(0.0, abs=1e-6)
    ex, ey = cal.pixel_to_world(420.0, 240.0)
    assert ex == pytest.approx(60.0, abs=1e-4)
    assert ey == pytest.approx(0.0, abs=1e-4)

    # Rim-point Kasa fit on 5 points along circle centered at (200, 150), r=100 px, diameter=100 cm
    angles = [0.0, 1.1, 2.3, 3.7, 5.1]
    rim = [[200.0 + 100.0 * math.cos(a), 150.0 + 100.0 * math.sin(a)] for a in angles]
    cal_rim = PlanarCalibration.from_circle_rim_points(rim, 100.0)
    cx_w, cy_w = cal_rim.pixel_to_world(200.0, 150.0)
    assert cx_w == pytest.approx(0.0, abs=1e-4)
    assert cy_w == pytest.approx(0.0, abs=1e-4)

    # JSON load round-trip for circle calibration
    cal_json = tmp_path / "barnes_circle_cal.json"
    cal_json.write_text(
        json.dumps({"circle_rim_points_px": rim, "diameter_cm": 100.0}),
        encoding="utf-8",
    )
    loaded_cal = PlanarCalibration.load(cal_json)
    assert loaded_cal.px_per_cm_nominal == pytest.approx(2.0, abs=1e-3)

    # New pose presets
    presets = list_pose_schema_presets()
    assert "Mouse (6 keypoints)" in presets
    assert "Mouse Side-View / Corridor (11 keypoints)" in presets
    s6 = get_pose_schema_preset("Mouse (6 keypoints)")
    assert len(s6.keypoints) == 6 and s6.validate() == []
    s11 = get_pose_schema_preset("Mouse Side-View / Corridor (11 keypoints)")
    assert len(s11.keypoints) == 11 and s11.validate() == []

    # Perception router object-interaction & transparent-barrier routing
    plan_fpct_direct = recommend_perception_representation(
        PerceptionTaskSpec(
            task_goal="social_contact",
            requires_metric_kinematics=False,
            requires_object_interaction=True,
            has_transparent_barrier=True,
            camera_view="side",
            num_animals=2,
            recording_minutes=2.0,
        )
    )
    assert plan_fpct_direct.quadrant == QUADRANT_Q1
    assert plan_fpct_direct.should_estimate_keypoints is False

    plan_fpct_kin = recommend_perception_representation(
        PerceptionTaskSpec(
            task_goal="kinematics",
            requires_metric_kinematics=True,
            requires_object_interaction=True,
            has_transparent_barrier=True,
            camera_view="side",
            num_animals=2,
            recording_minutes=15.0,
        )
    )
    assert plan_fpct_kin.quadrant == QUADRANT_Q4


def test_spatial_calibration_dialog_circle_mode_and_zone_studio_handoff(
    tmp_path: Path,
) -> None:
    """Headless Qt test for Circle Calibration GUI mode and Zone Studio contested-zone handoff."""
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from qtpy import QtWidgets

    from annolid.gui.widgets.place_preference_dialog import TrackingAnalyzerDialog
    from annolid.gui.widgets.spatial_calibration_dialog import SpatialCalibrationDialog

    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])

    # 1. SpatialCalibrationDialog Circular Arena (3+ Rim Points) mode
    cal_dlg = SpatialCalibrationDialog()
    try:
        circle_idx = cal_dlg.mode_combo.findData("circle")
        assert circle_idx >= 0
        cal_dlg.mode_combo.setCurrentIndex(circle_idx)
        cal_dlg.diameter_cm_spin.setValue(120.0)
        angles = [0.0, 1.5, 3.1, 4.7]
        rim_pts = [
            (300.0 + 120.0 * math.cos(a), 240.0 + 120.0 * math.sin(a)) for a in angles
        ]
        cal_dlg.canvas.set_points(rim_pts)
        assert cal_dlg.calibration is not None
        assert cal_dlg.calibration.px_per_cm_nominal == pytest.approx(2.0, abs=1e-2)
        saved = cal_dlg.save_to_path(tmp_path / "circle_cal_gui.json")
        assert saved.is_file()
        loaded = PlanarCalibration.load(saved)
        assert loaded.px_per_cm_nominal == pytest.approx(2.0, abs=1e-2)
    finally:
        cal_dlg.deleteLater()

    # 2. Zone Analysis Studio entry rule & Contested Zones -> Social Hierarchy CSV handoff
    zone_json = tmp_path / "wst_zones.json"
    zone_json.write_text(
        json.dumps(
            {
                "version": "5.0",
                "shapes": [
                    build_zone_shape(
                        "warm_spot",
                        [[0.0, 0.0], [100.0, 100.0]],
                        shape_type="rectangle",
                        zone_kind="target_zone",
                    )
                ],
                "imagePath": "wst.mp4",
                "imageHeight": 200,
                "imageWidth": 200,
            }
        ),
        encoding="utf-8",
    )
    track_csv = tmp_path / "wst_tracking.csv"
    t_rows = ["frame_number,instance_name,x1,y1,x2,y2,cx,cy,class_score"]
    for f in range(30):
        # M2 occupies warm_spot on frames 0..14, then M1 enters at frame 10 and M2 leaves at frame 15
        m1_x = 150.0 if f < 10 else 50.0
        m2_x = 50.0 if f < 15 else 150.0
        t_rows.append(f"{f},M1,{m1_x - 5},45,{m1_x + 5},55,{m1_x},50,0.95")
        t_rows.append(f"{f},M2,{m2_x - 5},45,{m2_x + 5},55,{m2_x},50,0.95")
    track_csv.write_text("\n".join(t_rows) + "\n", encoding="utf-8")

    z_dlg = TrackingAnalyzerDialog(
        video_path=str(track_csv),
        zone_path=str(zone_json),
        fps=30.0,
    )
    try:
        paw_idx = z_dlg.entry_rule_combo.findData("all_paws_inside")
        assert paw_idx >= 0
        z_dlg.entry_rule_combo.setCurrentIndex(paw_idx)
        assert z_dlg._selected_entry_rule() == "all_paws_inside"

        out_disp = tmp_path / "wst_displacements.csv"
        res = z_dlg.export_contested_zones_to_social_hierarchy(
            tracking_csv=track_csv,
            output_csv=out_disp,
            open_studio=False,
        )
        assert res is not None
        assert out_disp.is_file()
        assert len(res["displacements"]) >= 1
        assert res["displacements"][0].winner == "M1"
        assert res["displacements"][0].loser == "M2"
        assert "Contested Zone Occupancy" in z_dlg.report_preview_text.toPlainText()
    finally:
        z_dlg.deleteLater()


def test_fpct_and_tube_threejs_viewer_payload_and_bridge(tmp_path: Path) -> None:
    """Verify FPCT movable_block_x_m flows from MuJoCo -> NDJSON -> viewer.py -> Three.js bridge."""
    mujoco = pytest.importorskip("mujoco")
    _ = mujoco
    from annolid.simulation.mouse_mujoco_tasks import (
        MouseBehaviorTaskConfig,
        export_task_annolid_ndjson,
        run_mouse_behavior_task,
    )
    from annolid.simulation.viewer import (
        build_simulation_view_payload,
        export_simulation_view_payload,
    )

    res = run_mouse_behavior_task(
        MouseBehaviorTaskConfig(
            task="fpct_competition",
            strain="agouti",
            partner_strain="c57bl6",
            duration_sec=1.0,
            control_dt=0.05,
            seed=7,
        )
    )
    ndjson_p = export_task_annolid_ndjson(res, tmp_path / "fpct_viewer.ndjson")
    raw_payload = build_simulation_view_payload(ndjson_p)
    assert raw_payload["frames"]
    assert "movable_block_x_m" in raw_payload["frames"][-1]
    assert raw_payload["frames"][-1]["movable_block_x_m"] > 0.0

    exported_json = export_simulation_view_payload(
        ndjson_p, out_dir=tmp_path / "viewer"
    )
    viewer_payload = json.loads(exported_json.read_text(encoding="utf-8"))
    assert viewer_payload["mesh"]["is_dyad"] is True
    assert viewer_payload["mesh"]["task"] == "fpct_competition"

    bridge_js = Path(
        "annolid/gui/assets/threejs/mouse_mujoco_viewer_bridge.js"
    ).read_text(encoding="utf-8")
    viewer_js = Path("annolid/gui/assets/threejs/annolid_threejs_viewer.js").read_text(
        encoding="utf-8"
    )
    for token in (
        "task === 'fpct_competition'",
        "task === 'tube_test'",
        "fpct_movable_block",
        "updateForFrame",
        "movable_block_x_m",
    ):
        assert token in bridge_js
    assert "fpct_competition" in viewer_js and "tube_test" in viewer_js


def test_unified_report_and_excel_embed_hierarchy_svgs_and_cohort_posthoc(
    tmp_path: Path,
) -> None:
    """Verify 3-group Tukey/Dunn post-hoc + Social Hierarchy/Stability SVGs in HTML, MD, and Excel."""
    import xml.etree.ElementTree as ET
    import zipfile

    from annolid.behavior.cohort import (
        CohortRecordingSpec,
        analyze_behavior_cohort,
    )
    from annolid.behavior.cohort_reporting import (
        compose_cohort_html_report,
        compose_cohort_markdown_report,
        write_behavior_excel_workbook,
    )
    from annolid.behavior.social_hierarchy import audit_competition_confounds
    from annolid.services.unified_reporting import (
        build_unified_analysis_report,
        run_unified_report_cli,
    )

    # 1. Build 3-group BORIS event CSVs with strong group separation on 'push'
    manifest_rows = ["recording_id,group,events_csv,session_duration_s"]
    specs: list[CohortRecordingSpec] = []
    group_durs = {
        "Control": [12.0, 14.0, 13.0],
        "Defeat": [2.0, 3.0, 2.5],
        "Rescue": [10.0, 11.5, 10.5],
    }
    for grp, durs in group_durs.items():
        for idx, dur in enumerate(durs, start=1):
            rec_id = f"{grp}_{idx}"
            ev_csv = tmp_path / f"{rec_id}_events.csv"
            ev_csv.write_text(
                "Recording time,Subject,Behavior,Event\n"
                f"1.0,M_{rec_id},push,START\n"
                f"{1.0 + dur:.2f},M_{rec_id},push,STOP\n",
                encoding="utf-8",
            )
            manifest_rows.append(f"{rec_id},{grp},{ev_csv},30.0")
            specs.append(
                CohortRecordingSpec(
                    recording_id=rec_id,
                    group=grp,
                    events_csv=ev_csv,
                    session_duration_s=30.0,
                )
            )
    manifest_csv = tmp_path / "cohort_manifest.csv"
    manifest_csv.write_text("\n".join(manifest_rows) + "\n", encoding="utf-8")

    cohort_rep = analyze_behavior_cohort(specs, transition_permutations=0)
    assert cohort_rep.comparisons
    push_cmp = cohort_rep.comparisons[0]
    assert len(push_cmp.tukey_posthoc) == 3
    assert len(push_cmp.dunn_posthoc) == 3
    assert any(r["p_adj"] < 0.05 for r in push_cmp.tukey_posthoc)

    cohort_html = compose_cohort_html_report(cohort_rep)
    cohort_md = compose_cohort_markdown_report(cohort_rep)
    assert "Pairwise Post-Hoc Comparisons (Tukey-Kramer &amp; Dunn-Holm)" in cohort_html
    assert "Pairwise Post-Hoc Comparisons (Tukey-Kramer & Dunn-Holm)" in cohort_md

    cohort_xlsx = write_behavior_excel_workbook(
        tmp_path / "cohort_only.xlsx", cohort_report=cohort_rep
    )
    with zipfile.ZipFile(cohort_xlsx) as zf:
        wb = ET.fromstring(zf.read("xl/workbook.xml"))
        c_sheets = [
            el.attrib.get("name") for el in wb.iter() if el.tag.endswith("sheet")
        ]
    assert "Post-Hoc Comparisons" in c_sheets

    # 2. Build directed interactions + multi-assay rankings + confound audit
    inter_csv = tmp_path / "directed_interactions.csv"
    inter_csv.write_text(
        "timestamp_s,winner,loser,behavior\n"
        "1.0,Alpha,Beta,push\n"
        "2.0,Alpha,Gamma,push\n"
        "3.0,Beta,Gamma,push\n"
        "4.0,Alpha,Beta,push\n",
        encoding="utf-8",
    )
    rank_csv = tmp_path / "multi_assay_ranks.csv"
    rank_csv.write_text(
        "subject,FPCT,Tube,WST\nAlpha,1,1,1\nBeta,2,2,2\nGamma,3,3,3\n",
        encoding="utf-8",
    )
    audit = audit_competition_confounds(left_entry_wins=6, total_side_trials=12)

    out_dir = tmp_path / "unified_report"
    arts = build_unified_analysis_report(
        tmp_path,
        output_dir=out_dir,
        interactions_csv=inter_csv,
        rankings_csv=rank_csv,
        cohort_manifest=manifest_csv,
        confound_audit=audit,
        export_xlsx=True,
        include_plots=False,
    )
    html_text = arts.html_path.read_text(encoding="utf-8")
    md_text = arts.markdown_path.read_text(encoding="utf-8")
    assert html_text.count("<svg") >= 4
    assert "Social Hierarchy, Stability &amp; Dominance" in html_text
    assert "Rank Stability Heatmap" in html_text
    assert "Competition Confound Audit" in html_text
    assert "Cohort Group Comparisons &amp; Post-Hoc Tests" in html_text
    assert "Pairwise Post-Hoc Comparisons (Tukey-Kramer &amp; Dunn-Holm)" in html_text
    assert "Multi-Assay / Multi-Day Rank Stability" in md_text
    assert "Competition Confound Audit" in md_text
    assert "Pairwise Post-Hoc Comparisons (Tukey-Kramer & Dunn-Holm)" in md_text

    assert arts.xlsx_path is not None and arts.xlsx_path.is_file()
    with zipfile.ZipFile(arts.xlsx_path) as zf:
        wb = ET.fromstring(zf.read("xl/workbook.xml"))
        sheets = [el.attrib.get("name") for el in wb.iter() if el.tag.endswith("sheet")]
    for expected_sheet in (
        "Group Summary",
        "Comparisons",
        "Post-Hoc Comparisons",
        "Social Hierarchy",
        "Sociomatrix",
        "Rank Stability",
        "Confound Audit",
    ):
        assert expected_sheet in sheets

    # 3. Smoke-check CLI runner with the new flags
    cli_out = tmp_path / "unified_cli_out"
    rc = run_unified_report_cli(
        source_path=tmp_path,
        output_dir=cli_out,
        interactions_csv=inter_csv,
        rankings_csv=rank_csv,
        cohort_manifest=manifest_csv,
        export_xlsx=True,
        include_plots=False,
        json_stdout=True,
    )
    assert rc == 0
    assert (cli_out / "analysis_report.html").is_file()
    assert (cli_out / "analysis_workbook.xlsx").is_file()


def test_whole_brain_fpct_block_push_and_triad_perturbation(tmp_path: Path) -> None:
    """Verify whole-brain FPCT pushes block and L-SNr silencing flips Alpha in triad experiment."""
    mujoco = pytest.importorskip("mujoco")
    _ = mujoco
    from annolid.behavior.social_hierarchy import (
        load_assay_rankings_csv,
        load_interactions_csv,
    )
    from annolid.simulation.mouse_mujoco_dominance import (
        export_whole_brain_triad_artifacts,
        run_whole_brain_dominance_triad_experiment,
    )
    from annolid.simulation.mouse_mujoco_tasks import (
        MouseBehaviorTaskConfig,
        run_mouse_behavior_task,
    )

    # Regression: whole_brain_rate_ei must physically move the FPCT block (wall reflex disabled)
    wb_res = run_mouse_behavior_task(
        MouseBehaviorTaskConfig(
            task="fpct_competition",
            duration_sec=3.0,
            control_dt=0.02,
            seed=7,
            controller_mode="whole_brain_rate_ei",
        )
    )
    assert float(wb_res.metrics["max_abs_block_disp_m"]) > 0.005

    # Compact triad experiment (FPCT, Baseline Intact vs Alpha L-SNr Silenced)
    exp = run_whole_brain_dominance_triad_experiment(
        tasks=("fpct_competition",),
        counterbalance_sides=False,
        include_recovery=False,
        duration_sec=3.5,
        seed=7,
    )
    base_ranks = exp["session_rankings"]["baseline_intact__fpct_competition"]
    sil_ranks = exp["session_rankings"]["lsnr_silenced__fpct_competition"]
    assert base_ranks == {"Alpha": 1.0, "Beta": 2.0, "Gamma": 3.0}
    assert sil_ranks["Alpha"] > base_ranks["Alpha"]
    assert sil_ranks["Beta"] < sil_ranks["Gamma"]

    # Verify unilateral L-SNr silencing suppressed left SNr rate in Alpha's brain
    sil_alpha_left_snr = [
        tr["left_mean_snr_lr"][0]
        for tr in exp["trials"]
        if tr["phase"] == "lsnr_silenced"
        and tr["left_subject"] == "Alpha"
        and tr["left_perturbed"]
    ]
    assert sil_alpha_left_snr and max(sil_alpha_left_snr) < 0.05

    # Artifact export round-trips cleanly into social hierarchy loaders
    exported = export_whole_brain_triad_artifacts(exp, tmp_path / "triad_export")
    assert exported["json"].is_file()
    loaded_events = load_interactions_csv(exported["interactions_csv"])
    assert len(loaded_events) >= 4
    loaded_ranks = load_assay_rankings_csv(exported["rankings_csv"])
    assert set(loaded_ranks.keys()) == {
        "baseline_intact__fpct_competition",
        "lsnr_silenced__fpct_competition",
    }
