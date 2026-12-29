"""Tests for visual paradigm discovery, adaptive boundary refinement, ethogram hierarchy,
and deterministic invariant morphological state discovery."""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path

import numpy as np
import pytest

from annolid.agents.assay_agent import AssayInferenceAgent
from annolid.agents.coding_agent import AnalysisCodingAgent
from annolid.agents.feature_agent import FeaturePlanningAgent
from annolid.agents.segmentation_agent import BehaviorSegmentationAgent
from annolid.core.agent.tools.behavior_discovery import (
    BehaviorParadigmDiscoverTool,
    MorphologyStateDiscoveryTool,
    RefineBehaviorTimelineTool,
)
from annolid.domain.behavior_agent import BehaviorSegment, TaskPlan, TrackArtifact
from annolid.engine.cli import main as cli_main
from annolid.services.behavior_agent import (
    BehaviorAgentArtifactStore,
    SpecializedBehaviorAgentPipeline,
)
from annolid.services.behavior_agent.boundary_refinement import (
    build_ethogram_hierarchy,
    compute_adaptive_half_window,
    refine_segment_boundaries,
)
from annolid.services.behavior_agent.visual_paradigm import (
    discover_visual_paradigm,
    extract_visual_motion_telemetry,
    select_motion_stratified_indices,
)
from annolid.services.morphology_state_discovery import (
    EntityFrameObservation,
    compute_frame_shape_descriptor,
    discover_morphology_states,
    load_entity_observations_from_source,
)


def _circle_polygon(
    cx: float = 100.0,
    cy: float = 100.0,
    radius: float = 30.0,
    n_pts: int = 36,
    *,
    indent_angle: float | None = None,
    indent_depth: float = 0.45,
    jitter: np.ndarray | None = None,
) -> tuple[tuple[float, float], ...]:
    pts: list[tuple[float, float]] = []
    for i in range(n_pts):
        theta = (2.0 * math.pi * i) / float(n_pts)
        r = radius
        if indent_angle is not None:
            diff = abs(
                math.atan2(
                    math.sin(theta - indent_angle), math.cos(theta - indent_angle)
                )
            )
            if diff < 0.65:
                r = radius * (1.0 - indent_depth * math.cos(diff * math.pi / 1.3))
        x = cx + r * math.cos(theta)
        y = cy + r * math.sin(theta)
        if jitter is not None:
            x += float(jitter[i, 0])
            y += float(jitter[i, 1])
        pts.append((round(x, 4), round(y, 4)))
    return tuple(pts)


def _square_polygon(
    cx: float = 100.0,
    cy: float = 100.0,
    half: float = 25.0,
    jitter: np.ndarray | None = None,
) -> tuple[tuple[float, float], ...]:
    base = [
        (cx - half, cy - half),
        (cx + half, cy - half),
        (cx + half, cy + half),
        (cx - half, cy + half),
    ]
    if jitter is None:
        return tuple(base)
    return tuple(
        (round(x + float(jitter[i, 0]), 4), round(y + float(jitter[i, 1]), 4))
        for i, (x, y) in enumerate(base)
    )


# ---------------------------------------------------------------------------
# 1. Motion-Stratified Visual Paradigm Discovery & Q1-Q4 Router Bridge
# ---------------------------------------------------------------------------


def test_motion_stratified_sampling_captures_burst_peaks_and_anchors() -> None:
    probe_ids = list(range(0, 240, 10))
    energies = [0.002] * len(probe_ids)
    # Place a sharp behavioral burst around probe index 7 (frame 70).
    energies[7] = 0.28
    energies[15] = 0.19

    selected = select_motion_stratified_indices(probe_ids, energies, max_samples=6)
    assert len(selected) == 6
    assert selected[0] == 0
    assert selected[-1] == 230
    assert 70 in selected
    assert 150 in selected
    assert selected == sorted(set(selected))


def test_zero_context_slow_morphological_discovery_bridges_to_router() -> None:
    # 20 frames with tiny incremental brightness drift -> slow_morphological regime.
    frames = [
        np.full((48, 64, 3), fill_value=80 + (i // 3), dtype=np.uint8)
        for i in range(20)
    ]
    spec = discover_visual_paradigm(
        video=None,
        frames=frames,
        context={"fps": 10.0},
        max_samples=6,
    )
    assert spec.assay_type == "open_domain:slow_morphological_dynamics"
    assert spec.temporal_regime == "slow_morphological"
    assert spec.needs_user_confirmation is True
    assert spec.routing_plan["quadrant"] in {"Q1", "Q2", "Q3", "Q4"}
    assert "system1_backend" in spec.routing_plan
    assert len(spec.motion_telemetry["sampled_frame_indices"]) == 6


def test_vlm_contact_sheet_discovery_cross_taxa_and_feature_planning() -> None:
    frames = []
    for i in range(18):
        img = np.zeros((48, 64, 3), dtype=np.uint8)
        # Moving bright block generates realistic episodic motion energy.
        x0 = 4 + (i * 2) % 40
        img[16:32, x0 : x0 + 12, :] = 220
        frames.append(img)

    calls: list[tuple[tuple[int, ...], str]] = []

    def _mock_vlm(contact_sheet: np.ndarray, prompt: str) -> str:
        calls.append((tuple(contact_sheet.shape), prompt))
        return json.dumps(
            {
                "assay_type": "open_domain:cephalopod_camouflage",
                "domain_taxa": "aquatic",
                "camera_view": "top",
                "subject_count_estimate": 1,
                "has_arena_objects": True,
                "objectives": ["quantify pattern matching latency to substrate"],
                "target_features": ["mantle_mask", "substrate_contrast", "arm_posture"],
                "candidate_behaviors": [
                    "mottle_pattern",
                    "disruptive_pattern",
                    "jet_retreat",
                ],
                "confidence": 0.91,
                "rationale": "Single cephalopod dynamically matching patterned arena substrate.",
            }
        )

    assay_agent = AssayInferenceAgent(vlm_callable=_mock_vlm, max_samples=6)
    res = assay_agent.infer(
        "/tmp/unlabeled_clip.mp4",
        context={"fps": 30.0},
        frames=frames,
    )
    assert len(calls) == 1  # Single contact-sheet call instead of 6 separate calls.
    assert calls[0][0][2] == 3
    assert res.assay_type == "open_domain:cephalopod_camouflage"
    assert res.paradigm_spec is not None
    assert res.paradigm_spec.domain_taxa == "aquatic"
    assert res.paradigm_spec.needs_user_confirmation is False
    assert res.paradigm_spec.routing_plan["quadrant"] in {"Q1", "Q2", "Q3", "Q4"}

    feat = FeaturePlanningAgent().plan(res.assay_type, paradigm_spec=res.paradigm_spec)
    assert "mantle_mask" in feat.target_features
    assert "quantify pattern matching latency to substrate" in feat.objectives


def test_vlm_malformed_response_falls_back_cleanly() -> None:
    frames = [np.full((32, 32, 3), i * 10, dtype=np.uint8) for i in range(8)]

    def _bad_vlm(_sheet: np.ndarray, _prompt: str) -> str:
        return "not valid json at all"

    spec = discover_visual_paradigm(
        "/tmp/mouse_open_field.mp4",
        frames=frames,
        context={"fps": 30.0},
        vlm_callable=_bad_vlm,
    )
    assert spec.assay_type == "open_field"
    assert spec.confidence >= 0.85


# ---------------------------------------------------------------------------
# 2. Adaptive Boundary Refinement & Lossless Ethogram Hierarchy
# ---------------------------------------------------------------------------


def test_adaptive_half_window_scales_across_regimes() -> None:
    segs = [BehaviorSegment("s1", "attack", 10, 40)]
    w_fast = compute_adaptive_half_window(
        segs, fps=30.0, temporal_regime="fast_kinematic"
    )
    w_epi = compute_adaptive_half_window(
        segs, fps=30.0, temporal_regime="episodic_behavioral"
    )
    w_slow = compute_adaptive_half_window(
        segs, fps=30.0, temporal_regime="slow_morphological"
    )
    assert w_fast <= w_epi <= w_slow
    assert w_slow > w_fast


def test_step_contrast_snaps_shifted_boundaries_with_zero_vlm_calls() -> None:
    # Sharp bout on frames [15, 34]; initial noisy segment is [19, 31].
    signal = {f: (10.0 if 15 <= f <= 34 else 0.2) for f in range(50)}
    seg = BehaviorSegment(
        segment_id="seg_1",
        label="attack",
        start_frame=19,
        end_frame=31,
        confidence=0.90,
    )
    vlm_calls = 0

    def _unexpected_vlm(*_args):
        nonlocal vlm_calls
        vlm_calls += 1
        return 20

    res = refine_segment_boundaries(
        [seg],
        frame_signal=signal,
        fps=30.0,
        half_window_frames=8,
        sharpness_threshold=0.55,
        vlm_boundary_callable=_unexpected_vlm,
    )
    assert vlm_calls == 0
    assert res.escalated_count == 0
    assert res.segments[0].start_frame == 15
    assert res.segments[0].end_frame == 34
    assert res.refined_boundary_count == 2
    assert res.segments[0].meta["boundary_refinement"]["delta_start_frames"] == -4
    assert res.segments[0].meta["boundary_refinement"]["delta_end_frames"] == 3


def test_uncertainty_gate_escalates_ambiguous_boundary_and_clamps_vlm() -> None:
    # Flat signal -> low sharpness -> must escalate to VLM; VLM returns wild out-of-range frame.
    signal = {f: 1.0 for f in range(60)}
    seg = BehaviorSegment("seg_ambig", "grooming", 20, 35, confidence=0.45)

    def _wild_vlm(_seg, btype, window_frames, _grid):
        assert len(window_frames) >= 2
        return {
            "refined_frame": 9999 if btype == "offset" else -50,
            "rationale": "out of bounds",
        }

    res = refine_segment_boundaries(
        [seg],
        frame_signal=signal,
        half_window_frames=5,
        min_frame=0,
        max_frame=59,
        vlm_boundary_callable=_wild_vlm,
    )
    assert res.escalated_count == 2
    # Must clamp strictly inside [orig - half_win, orig + half_win].
    assert 15 <= res.segments[0].start_frame <= 25
    assert 30 <= res.segments[0].end_frame <= 40
    assert res.segments[0].start_frame <= res.segments[0].end_frame


def test_non_overlap_invariant_preserved_for_disjoint_same_label_bouts() -> None:
    signal = {f: (8.0 if (10 <= f <= 20 or 23 <= f <= 35) else 0.1) for f in range(45)}
    segs = [
        BehaviorSegment("s1", "sniffing", 12, 18, confidence=0.9),
        BehaviorSegment("s2", "sniffing", 24, 32, confidence=0.9),
    ]
    res = refine_segment_boundaries(segs, frame_signal=signal, half_window_frames=8)
    assert res.segments[0].end_frame < res.segments[1].start_frame


def test_ethogram_hierarchy_conservation_and_protected_contrast_guardrails() -> None:
    segs = [
        BehaviorSegment("s1", "supported_rearing", 0, 9),
        BehaviorSegment("s2", "unsupported_rearing", 10, 19),
        BehaviorSegment("s3", "novel_object_investigation", 20, 34),
        BehaviorSegment("s4", "familiar_object_investigation", 35, 44),
        BehaviorSegment("s5", "attack", 50, 59),
        BehaviorSegment("s6", "nose_to_nose_sniffing", 60, 69),
    ]

    # Adversarial semantic grouper tries to collapse every protected contrast!
    def _bad_llm_grouper(labels: list[str], _assay: str) -> dict[str, str]:
        return {lbl: "merged_everything" for lbl in labels}

    annotated, summary = build_ethogram_hierarchy(
        segs,
        assay_type="social_interaction",
        semantic_grouper=_bad_llm_grouper,
        enforce_protected_contrasts=True,
    )
    assert summary.conservation_verified is True
    assert sum(summary.fine_frame_totals.values()) == sum(
        summary.coarse_frame_totals.values()
    )
    assert len(summary.rejected_merges) >= 3
    # Every protected pair must remain in distinct coarse buckets!
    assert (
        summary.fine_to_coarse["supported_rearing"]
        != summary.fine_to_coarse["unsupported_rearing"]
    )
    assert (
        summary.fine_to_coarse["novel_object_investigation"]
        != summary.fine_to_coarse["familiar_object_investigation"]
    )
    assert (
        summary.fine_to_coarse["attack"]
        != summary.fine_to_coarse["nose_to_nose_sniffing"]
    )
    # Fine labels are never overwritten!
    assert [s.label for s in annotated] == [s.label for s in segs]


# ---------------------------------------------------------------------------
# 3. Deterministic Invariant Shape-Dynamics Morphological State Discovery
# ---------------------------------------------------------------------------


def test_geometric_descriptors_distinguish_clean_vs_indented_contour() -> None:
    clean = compute_frame_shape_descriptor(
        EntityFrameObservation("obj", 0, polygon=_circle_polygon())
    )
    indented = compute_frame_shape_descriptor(
        EntityFrameObservation(
            "obj", 1, polygon=_circle_polygon(indent_angle=0.5, indent_depth=0.55)
        )
    )
    assert clean is not None and indented is not None
    assert clean.solidity > 0.98
    assert indented.solidity < clean.solidity - 0.04
    assert indented.radial_roughness > clean.radial_roughness + 0.08


def test_static_null_gate_keeps_jittered_rigid_square_as_one_state() -> None:
    rng = np.random.default_rng(7)
    obs = [
        EntityFrameObservation(
            entity_id="square_obj",
            frame_index=f,
            polygon=_square_polygon(jitter=rng.normal(0.0, 0.25, size=(4, 2))),
        )
        for f in range(40)
    ]
    vlm_called = False

    def _never_called(_eid, _states):
        nonlocal vlm_called
        vlm_called = True
        return {}

    summary = discover_morphology_states(obs, vlm_consolidator=_never_called)
    assert summary.state_count == 1
    assert summary.state_change_detected is False
    assert summary.selection_criterion == "static_null_gate"
    assert summary.states[0]["label"] == "uniform_static"
    assert vlm_called is False


def test_discovers_deformed_states_suppresses_flicker_and_is_deterministic() -> None:
    rng = np.random.default_rng(123)
    obs: list[EntityFrameObservation] = []
    for f in range(48):
        # Clean circle on [0..15] and [32..47], indented on [16..31],
        # plus a 1-frame segmentation flicker at frame 7!
        is_indented = (16 <= f <= 31) or (f == 7)
        poly = _circle_polygon(
            indent_angle=0.2 if is_indented else None,
            indent_depth=0.55,
            jitter=rng.normal(0.0, 0.15, size=(36, 2)),
        )
        obs.append(EntityFrameObservation("round_obj", f, polygon=poly))

    run_a = discover_morphology_states(obs, min_dwell_frames=3, seed=42)
    run_b = discover_morphology_states(obs, min_dwell_frames=3, seed=42)

    assert run_a.to_dict() == run_b.to_dict()
    assert run_a.state_change_detected is True
    assert run_a.state_count == 2
    labels = {s["label"] for s in run_a.states}
    assert any("indented" in lbl for lbl in labels)
    # 1-frame flicker at frame 7 must be suppressed -> exactly 3 timeline segments!
    assert len(run_a.timeline_segments) == 3
    assert run_a.timeline_segments[0]["start_frame"] == 0
    assert run_a.timeline_segments[-1]["end_frame"] == 47
    assert sum(sum(v.values()) for v in run_a.transition_matrix.values()) == 2


def test_vlm_consolidator_merges_equivalent_clusters() -> None:
    obs = []
    for f in range(36):
        if f < 12:
            poly = _circle_polygon(radius=30.0)
        elif f < 24:
            poly = _circle_polygon(radius=30.0, indent_angle=0.0, indent_depth=0.55)
        else:
            poly = _circle_polygon(radius=30.0, indent_angle=1.5, indent_depth=0.55)
        obs.append(EntityFrameObservation("target_obj", f, polygon=poly))

    def _consolidate(_eid: str, states: list[dict]) -> dict[int, str]:
        out: dict[int, str] = {}
        for s in states:
            if s["mean_descriptors"]["solidity"] < 0.95:
                out[s["state_id"]] = "dented_edge"
            else:
                out[s["state_id"]] = "intact_round"
        return out

    res = discover_morphology_states(obs, vlm_consolidator=_consolidate)
    assert res.selection_criterion == "bic_silhouette_vlm_consolidated"
    assert {s["label"] for s in res.states} == {"intact_round", "dented_edge"}
    assert sum(s["frame_count"] for s in res.states) == 36


def test_dual_storage_loader_merges_ndjson_and_disk_json(tmp_path: Path) -> None:
    # Write 10 frames into NDJSON store, override frame 5 on disk JSON.
    ndjson_path = tmp_path / "session_annotations.ndjson"
    lines = []
    for f in range(10):
        lines.append(
            json.dumps(
                {
                    "frame": f,
                    "imagePath": f"frame_{f:04d}.png",
                    "shapes": [
                        {
                            "label": "mouse_1",
                            "shape_type": "polygon",
                            "points": [list(p) for p in _circle_polygon(radius=25.0)],
                        }
                    ],
                }
            )
        )
    ndjson_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Override frame 5 with an indented polygon on disk .json
    disk_json = tmp_path / "frame_0005.json"
    disk_json.write_text(
        json.dumps(
            {
                "imagePath": "frame_0005.png",
                "shapes": [
                    {
                        "label": "mouse_1",
                        "shape_type": "polygon",
                        "points": [
                            list(p)
                            for p in _circle_polygon(
                                radius=25.0, indent_angle=0.4, indent_depth=0.5
                            )
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    loaded = load_entity_observations_from_source(tmp_path)
    assert "mouse_1" in loaded
    assert len(loaded["mouse_1"]) == 10
    desc0 = compute_frame_shape_descriptor(loaded["mouse_1"][0])
    desc5 = compute_frame_shape_descriptor(loaded["mouse_1"][5])
    assert desc0 is not None and desc5 is not None
    assert desc5.solidity < desc0.solidity - 0.03
    assert desc5.radial_roughness > desc0.radial_roughness + 0.08


def test_segmentation_agent_refines_and_builds_hierarchy_with_artifacts() -> None:
    plan = TaskPlan(assay_type="open_field")
    artifacts = [
        TrackArtifact(
            artifact_id=f"a{f}",
            frame_index=f,
            track_id="mouse_1",
            label="mouse_1",
            bbox_xyxy=[10.0 + f * 1.5, 10.0, 30.0 + f * 1.5, 30.0],
            score=0.95,
        )
        for f in range(12)
    ]
    seg_agent = BehaviorSegmentationAgent()
    out = seg_agent.segment(plan=plan, artifacts=artifacts, fps=30.0)
    assert len(out.segments) == 1
    assert out.hierarchy is not None
    assert out.hierarchy.conservation_verified is True
    assert out.evidence[0]["hierarchy_conservation_verified"] is True


def test_extract_visual_motion_telemetry_classifies_fast_vs_slow_regimes() -> None:
    rng = np.random.default_rng(11)
    fast_frames = [
        rng.integers(0, 255, size=(32, 32, 3), dtype=np.uint8) for _ in range(12)
    ]
    fast_tel, fast_sampled = extract_visual_motion_telemetry(
        frames=fast_frames, fps=60.0, max_samples=4
    )
    assert fast_tel.temporal_regime == "fast_kinematic"
    assert len(fast_sampled) == 4


# ---------------------------------------------------------------------------
# 4. Pipeline, Agent Tools (Security Boundaries), and CLI Integration
# ---------------------------------------------------------------------------


def test_specialized_pipeline_integrates_all_three_capabilities(tmp_path: Path) -> None:
    tracks_path = tmp_path / "nor_tracks.ndjson"
    rows = []
    for f in range(24):
        is_indented = 8 <= f <= 16
        rows.append(
            json.dumps(
                {
                    "artifact_id": f"obj_{f}",
                    "frame_index": f,
                    "track_id": "round_obj",
                    "label": "round_obj",
                    "meta": {
                        "polygon": [
                            list(p)
                            for p in _circle_polygon(
                                indent_angle=0.3 if is_indented else None,
                                indent_depth=0.55,
                            )
                        ]
                    },
                }
            )
        )
    tracks_path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    pipeline = SpecializedBehaviorAgentPipeline(
        artifact_store=BehaviorAgentArtifactStore(tmp_path),
        coding_agent=AnalysisCodingAgent(provider="deterministic"),
    )
    res = pipeline.run(
        video_path=tmp_path / "mouse_nor.mp4",
        run_id="run_integrated_001",
        context={"prompt": "novel object recognition", "fps": 30.0},
        artifacts_ndjson=str(tracks_path),
    )
    assert res.task_plan.assay_type == "novel_object_recognition"
    manifest = json.loads(res.manifest_path.read_text(encoding="utf-8"))
    assert manifest["provenance"]["domain_taxa"] == "rodent"
    assert "recommended_quadrant" in manifest["provenance"]

    evidence_path = res.manifest_path.parent / manifest["artifacts"]["evidence"]
    stages = {
        json.loads(line)["stage"]
        for line in evidence_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    assert "morphology_state_discovery" in stages
    assert "assay_inference" in stages
    assert "behavior_segmentation" in stages


def test_agent_tools_execute_and_enforce_workspace_boundaries(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    outside = tmp_path / "outside"
    workspace.mkdir()
    outside.mkdir()
    outside_file = outside / "secret.ndjson"
    outside_file.write_text("{}\n", encoding="utf-8")

    # 1. Paradigm tool
    p_tool = BehaviorParadigmDiscoverTool(allowed_dir=workspace)
    out_p = workspace / "paradigm.json"
    raw_p = asyncio.run(
        p_tool.execute(
            prompt="zebrafish shoaling assay",
            fps=60.0,
            total_frames=3600,
            output_json=str(out_p),
        )
    )
    parsed_p = json.loads(raw_p)
    assert parsed_p["assay_type"] == "aquatic_locomotion"
    assert out_p.exists()
    with pytest.raises(PermissionError):
        asyncio.run(p_tool.execute(video_path=str(outside_file)))

    # 2. Morphology tool
    m_tool = MorphologyStateDiscoveryTool(allowed_dir=workspace)
    inline_obs = [
        {
            "entity_id": "square_obj",
            "frame_index": f,
            "polygon": [list(p) for p in _square_polygon()],
        }
        for f in range(12)
    ]
    raw_m = asyncio.run(m_tool.execute(observations=inline_obs))
    parsed_m = json.loads(raw_m)
    assert parsed_m["entities"]["square_obj"]["state_count"] == 1
    with pytest.raises(PermissionError):
        asyncio.run(m_tool.execute(source_path=str(outside_file)))

    # 3. Timeline refinement tool
    r_tool = RefineBehaviorTimelineTool(allowed_dir=workspace)
    raw_r = asyncio.run(
        r_tool.execute(
            segments=[
                {"label": "supported_rearing", "start_frame": 5, "end_frame": 15},
                {"label": "unsupported_rearing", "start_frame": 20, "end_frame": 30},
            ],
            frame_signal={
                str(f): (9.0 if (4 <= f <= 16 or 19 <= f <= 31) else 0.1)
                for f in range(40)
            },
            custom_mapping={
                "supported_rearing": "rearing_all",
                "unsupported_rearing": "rearing_all",
            },
        )
    )
    parsed_r = json.loads(raw_r)
    assert parsed_r["hierarchy"]["conservation_verified"] is True
    assert len(parsed_r["hierarchy"]["rejected_merges"]) == 1
    with pytest.raises(PermissionError):
        asyncio.run(r_tool.execute(segments_path=str(outside_file)))


def test_cli_subcommands_discover_paradigm_morphology_and_refine_timeline(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # 1. discover-paradigm
    out_p = tmp_path / "paradigm_cli.json"
    rc = cli_main(
        [
            "discover-paradigm",
            "--prompt",
            "morris water maze rodent spatial memory",
            "--fps",
            "30",
            "--total-frames",
            "1800",
            "-o",
            str(out_p),
            "--json",
        ]
    )
    assert rc == 0
    p_payload = json.loads(capsys.readouterr().out)
    assert p_payload["assay_type"] == "morris_water_maze"
    assert out_p.exists()

    # 2. discover-morphology-states
    ndjson_file = tmp_path / "morph_annotations.ndjson"
    rows = []
    for f in range(24):
        poly = _circle_polygon(
            indent_angle=0.2 if 8 <= f <= 16 else None, indent_depth=0.55
        )
        rows.append(
            json.dumps(
                {
                    "frame": f,
                    "shapes": [
                        {
                            "label": "target_disc",
                            "shape_type": "polygon",
                            "points": [list(p) for p in poly],
                        }
                    ],
                }
            )
        )
    ndjson_file.write_text("\n".join(rows) + "\n", encoding="utf-8")
    out_m = tmp_path / "morph_cli.json"
    rc = cli_main(
        [
            "discover-morphology-states",
            str(ndjson_file),
            "-o",
            str(out_m),
            "--json",
        ]
    )
    assert rc == 0
    m_payload = json.loads(capsys.readouterr().out)
    assert m_payload["entities"]["target_disc"]["state_change_detected"] is True
    assert out_m.exists()

    # 3. refine-timeline
    segs_file = tmp_path / "segments.json"
    segs_file.write_text(
        json.dumps(
            [
                {"label": "attack", "start_frame": 10, "end_frame": 25},
                {"label": "nose_to_nose_sniffing", "start_frame": 30, "end_frame": 45},
            ]
        ),
        encoding="utf-8",
    )
    out_r = tmp_path / "refined_cli.json"
    rc = cli_main(
        [
            "refine-timeline",
            str(segs_file),
            "--assay-type",
            "social_interaction",
            "-o",
            str(out_r),
            "--json",
        ]
    )
    assert rc == 0
    r_payload = json.loads(capsys.readouterr().out)
    assert r_payload["hierarchy"]["conservation_verified"] is True
    assert out_r.exists()


# ---------------------------------------------------------------------------
# 5. Adversarial Hardening & Residual-Risk Regression Tests
# ---------------------------------------------------------------------------


def test_insect_courtship_precedes_rodent_and_ignores_ancestor_dir_names() -> None:
    insect_spec = discover_visual_paradigm(
        "/tmp/exp01/drosophila_courtship_clip.mp4",
        context={"fps": 30.0},
    )
    assert insect_spec.assay_type == "insect_courtship"
    assert insect_spec.domain_taxa == "insect"

    # Ancestor folder named "social_interaction" must NOT taint an unnamed video!
    unnamed_spec = discover_visual_paradigm(
        "/tmp/social_interaction/clip_0042.mp4",
        context={"fps": 30.0},
    )
    assert unnamed_spec.assay_type == "unknown"
    assert unnamed_spec.needs_user_confirmation is True


def test_vlm_string_boolean_false_coerced_properly() -> None:
    frames = [np.full((32, 32, 3), i * 8, dtype=np.uint8) for i in range(8)]

    def _vlm_str_bool(_sheet: np.ndarray, _prompt: str) -> str:
        return json.dumps(
            {
                "assay_type": "open_field",
                "has_arena_objects": "false",
                "confidence": 0.9,
            }
        )

    spec = discover_visual_paradigm(
        "/tmp/clip.mp4", frames=frames, vlm_callable=_vlm_str_bool
    )
    assert spec.has_arena_objects is False


def test_sparse_large_frame_numbers_use_bounded_window_memory() -> None:
    # Frame indices > 10M would blow up memory if a dense recording array were allocated.
    base = 10_000_000
    signal = {base + f: (12.0 if 15 <= f <= 30 else 0.1) for f in range(0, 50)}
    seg = BehaviorSegment("s_far", "attack", base + 18, base + 27, confidence=0.9)
    res = refine_segment_boundaries([seg], frame_signal=signal, half_window_frames=6)
    assert res.segments[0].start_frame == base + 15
    assert res.segments[0].end_frame == base + 30


def test_low_confidence_sharp_boundary_still_escalates_to_vlm() -> None:
    signal = {f: (10.0 if 15 <= f <= 34 else 0.2) for f in range(50)}
    seg = BehaviorSegment("s_lowconf", "attack", 18, 31, confidence=0.40)
    escalated_types: list[str] = []

    def _vlm_cb(_seg, btype, _win, _grid):
        escalated_types.append(btype)
        return {
            "refined_frame": 16 if btype == "onset" else 33,
            "rationale": "visual check",
        }

    res = refine_segment_boundaries(
        [seg],
        frame_signal=signal,
        half_window_frames=6,
        sharpness_threshold=0.55,
        confidence_threshold=0.70,
        vlm_boundary_callable=_vlm_cb,
    )
    assert escalated_types == ["onset", "offset"]
    assert res.escalated_count == 2
    assert res.segments[0].start_frame == 16
    assert res.segments[0].end_frame == 33


def test_symmetric_non_overlap_prevents_earlier_bout_crushing_later_bout() -> None:
    # Activity spans both bouts; earlier bout offset must not encroach past midpoint.
    signal = {f: (8.0 if 10 <= f <= 35 else 0.1) for f in range(45)}
    segs = [
        BehaviorSegment("s1", "sniffing", 10, 20, confidence=0.9),
        BehaviorSegment("s2", "sniffing", 23, 35, confidence=0.9),
    ]
    res = refine_segment_boundaries(segs, frame_signal=signal, half_window_frames=10)
    assert res.segments[0].end_frame <= 21
    assert res.segments[1].start_frame >= 22
    assert res.segments[0].end_frame < res.segments[1].start_frame


def test_morphology_handles_nan_duplicates_tombstones_and_zones(tmp_path: Path) -> None:
    # 1. NaN polygon skipped safely; duplicate frame deduplicated cleanly.
    obs = [
        EntityFrameObservation(
            "m1", 0, polygon=((float("nan"), 0.0), (10.0, 0.0), (10.0, 10.0))
        ),
        EntityFrameObservation("m1", 1, polygon=_square_polygon(half=10.0)),
        EntityFrameObservation("m1", 1, polygon=_square_polygon(half=25.0)),
    ] + [
        EntityFrameObservation("m1", f, polygon=_square_polygon(half=25.0))
        for f in range(2, 14)
    ]
    summary = discover_morphology_states(obs)
    assert summary.frame_count == 13  # 1 NaN skipped, 1 duplicate deduplicated.
    assert summary.state_count == 1

    # 2. NDJSON tombstones remove prior frames AND zone polygons are skipped by default.
    ndjson = tmp_path / "exp_annotations.ndjson"
    ndjson.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "frame": 0,
                        "shapes": [
                            {
                                "label": "mouse_1",
                                "shape_type": "polygon",
                                "points": [list(p) for p in _square_polygon()],
                            },
                            {
                                "label": "zone_center",
                                "shape_type": "polygon",
                                "flags": {"zone": True},
                                "points": [list(p) for p in _square_polygon(half=40.0)],
                            },
                        ],
                    }
                ),
                json.dumps(
                    {
                        "frame": 1,
                        "shapes": [
                            {
                                "label": "mouse_1",
                                "shape_type": "polygon",
                                "points": [list(p) for p in _square_polygon()],
                            }
                        ],
                    }
                ),
                json.dumps({"frame": 0, "_deleted": True}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    loaded_no_zones = load_entity_observations_from_source(ndjson, include_zones=False)
    assert "zone_center" not in loaded_no_zones
    assert [o.frame_index for o in loaded_no_zones["mouse_1"]] == [1]

    # Re-check with non-deleted frame containing zone when include_zones=True
    ndjson2 = tmp_path / "exp2_annotations.ndjson"
    ndjson2.write_text(
        json.dumps(
            {
                "frame": 0,
                "shapes": [
                    {
                        "label": "zone_center",
                        "shape_type": "polygon",
                        "flags": {"zone": True},
                        "points": [list(p) for p in _square_polygon(half=40.0)],
                    }
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    assert "zone_center" not in load_entity_observations_from_source(
        ndjson2, include_zones=False
    )
    assert "zone_center" in load_entity_observations_from_source(
        ndjson2, include_zones=True
    )


def test_morphology_vlm_consolidation_recomputes_pooled_descriptors() -> None:
    # Three distinct geometric regimes -> consolidate two of them and verify pooled area mean.
    obs = []
    for f in range(36):
        if f < 12:
            poly = _circle_polygon(radius=20.0)
        elif f < 24:
            poly = _circle_polygon(radius=40.0)
        else:
            poly = _circle_polygon(radius=30.0, indent_angle=0.2, indent_depth=0.55)
        obs.append(EntityFrameObservation("obj", f, polygon=poly))

    # Merge every non-indented cluster into "round_pooled".
    def _merge(_eid: str, states: list[dict]) -> dict[int, str]:
        return {
            s["state_id"]: (
                "indented"
                if s["mean_descriptors"]["solidity"] < 0.96
                else "round_pooled"
            )
            for s in states
        }

    res = discover_morphology_states(obs, max_states=4, vlm_consolidator=_merge)
    pooled = next(s for s in res.states if s["label"] == "round_pooled")
    assert pooled["frame_count"] == 24
    # Exact pooled norm_area over r=20 (area ~400pi) and r=40 (area ~1600pi) vs median ~900pi
    # differs from either single sub-cluster alone (~0.44 or ~1.78 -> pooled ~1.11)!
    assert 0.85 < pooled["mean_descriptors"]["norm_area"] < 1.45


def test_vlm_adapters_enforce_privacy_and_roundtrip_with_mock_adapter() -> None:
    from annolid.services.behavior_agent.model_policy import PRIVACY_POLICY
    from annolid.services.behavior_agent.vlm_adapters import (
        build_configured_boundary_vlm_callable,
        build_configured_morphology_vlm_consolidator,
        build_configured_paradigm_vlm_callable,
    )

    with pytest.raises(PermissionError):
        build_configured_paradigm_vlm_callable(provider="openai", policy=PRIVACY_POLICY)

    requests_seen: list[dict] = []

    class _FakeAdapter:
        def __init__(self, **_kwargs):
            self.closed = False

        def predict(self, request):
            requests_seen.append(
                {
                    "task": request.task,
                    "has_image": bool(
                        request.image_path and Path(request.image_path).is_file()
                    ),
                    "text": request.text,
                }
            )
            if "refined_frame" in request.text:
                return '{"refined_frame": 17, "rationale": "clear paw lift"}'
            if "state_id" in request.text:
                return '{"0": "round_intact", "1": "edge_indented"}'
            return '{"assay_type": "open_field", "confidence": 0.92}'

        def close(self):
            self.closed = True

    p_cb = build_configured_paradigm_vlm_callable(
        provider="ollama", policy=PRIVACY_POLICY, adapter_factory=_FakeAdapter
    )
    sheet = np.zeros((32, 32, 3), dtype=np.uint8)
    raw_p = p_cb(sheet, "classify paradigm")
    assert "open_field" in str(raw_p)
    assert requests_seen[-1]["task"] == "caption"
    assert requests_seen[-1]["has_image"] is True

    b_cb = build_configured_boundary_vlm_callable(
        provider="ollama", policy=PRIVACY_POLICY, adapter_factory=_FakeAdapter
    )
    b_out = b_cb(BehaviorSegment("s1", "rearing", 15, 25), "onset", [14, 16, 18], sheet)
    assert b_out is not None and b_out["refined_frame"] == 17

    m_cb = build_configured_morphology_vlm_consolidator(
        provider="ollama", policy=PRIVACY_POLICY, adapter_factory=_FakeAdapter
    )
    m_out = m_cb("obj", [{"state_id": 0, "label": "compact_baseline"}])
    assert m_out["0"] == "round_intact"


def test_agent_tools_return_structured_error_on_malformed_numeric_args(
    tmp_path: Path,
) -> None:
    p_tool = BehaviorParadigmDiscoverTool(allowed_dir=tmp_path)
    out_p = json.loads(asyncio.run(p_tool.execute(max_samples="not_an_int")))
    assert "error" in out_p

    m_tool = MorphologyStateDiscoveryTool(allowed_dir=tmp_path)
    out_m = json.loads(
        asyncio.run(m_tool.execute(observations=[], static_null_threshold=-5.0))
    )
    assert "error" in out_m

    r_tool = RefineBehaviorTimelineTool(allowed_dir=tmp_path)
    out_r = json.loads(
        asyncio.run(
            r_tool.execute(
                segments=[{"label": "attack", "start_frame": 1, "end_frame": 5}],
                fps="NaN",
            )
        )
    )
    assert "error" in out_r
