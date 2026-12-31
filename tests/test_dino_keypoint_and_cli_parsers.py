"""Behavioral tests for DINO keypoint geometry/scoring/processor helpers and domain CLI parser builders."""

from __future__ import annotations

import argparse


import logging


from pathlib import Path


from types import SimpleNamespace

import numpy as np

import pytest

import torch


def test_dino_scoring_and_assignment_helpers_direct() -> None:
    from annolid.tracking import dino_keypoint_scoring as scoring
    from annolid.tracking.configuration import CutieDinoTrackerConfig
    from annolid.tracking.dino_keypoint_types import (
        Candidate,
        KeypointTrack,
        SupportProbe,
    )

    cfg = CutieDinoTrackerConfig(
        tracking_enable=True,
        tracking_instance_match_min_similarity=0.35,
        dinov3_backward_consistency=True,
        dinov3_backward_consistency_weight=0.4,
        candidate_prune_ratio=0.5,
        candidate_prune_min=2,
        part_shared_weight=0.3,
    )
    sc = scoring.UpdateScoringConfig.from_runtime(
        cfg,
        min_similarity=0.2,
        has_prev_matching_feats=True,
    )
    assert sc.effective_min_similarity == pytest.approx(0.35)
    assert sc.use_backward_consistency is True

    desc = scoring.normalize_descriptor(torch.tensor([3.0, 4.0, 0.0]))
    assert torch.allclose(desc, torch.tensor([0.6, 0.8, 0.0]), atol=1e-6)

    t_vis = KeypointTrack(
        key="m1::nose",
        storage_label="nose",
        instance_label="m1",
        display_label="nose",
        patch_rc=(1, 1),
        descriptor=desc,
        reference_descriptor=desc.clone(),
        last_position=(10.0, 10.0),
        quality=0.9,
        misses=0,
        baseline_similarity=0.85,
        manual_codebook=desc.unsqueeze(0),
    )
    t_miss = KeypointTrack(
        key="m1::ear",
        storage_label="ear",
        instance_label="m1",
        display_label="ear",
        patch_rc=(2, 2),
        descriptor=desc,
        reference_descriptor=desc.clone(),
        last_position=(20.0, 20.0),
        quality=0.2,
        misses=2,
    )

    assert scoring.manual_anchor_weight(t_vis, reference_weight=0.5) == pytest.approx(
        0.525, abs=1e-6
    )
    assert scoring.baseline_penalty(t_vis, 0.65, weight=0.5) == pytest.approx(
        0.1, abs=1e-6
    )
    assert (
        scoring.candidate_preselect_count(
            t_vis, 20, max_candidates=4, runtime_config=cfg
        )
        == 11
    )
    # Missed tracks disable pruning and search the full region.
    assert (
        scoring.candidate_preselect_count(
            t_miss, 20, max_candidates=4, runtime_config=cfg
        )
        == 20
    )

    # Scalar vs batch parity for backward consistency and support probes.
    torch.manual_seed(11)
    prev_feats = torch.randn((4, 4, 4), dtype=torch.float32)
    prev_feats = prev_feats / (
        torch.linalg.norm(prev_feats, dim=0, keepdim=True) + 1e-12
    )
    curr_feats = torch.randn((4, 4, 4), dtype=torch.float32)
    curr_feats = curr_feats / (
        torch.linalg.norm(curr_feats, dim=0, keepdim=True) + 1e-12
    )
    cand_rows = np.array([0, 1, 2], dtype=np.int64)
    cand_cols = np.array([1, 2, 3], dtype=np.int64)
    cand_descs = curr_feats[:, cand_rows, cand_cols]

    bw_batch = scoring.backward_consistency_scores_batch(
        cand_descs,
        previous_flat=prev_feats.reshape(4, -1),
        previous_grid_hw=(4, 4),
        previous_rc=(1, 2),
        weight=0.4,
        tolerance=1,
        search_radius=2,
    )
    bw_scalar = np.array(
        [
            scoring.backward_consistency_score(
                cand_descs[:, i],
                previous_feats=prev_feats,
                previous_rc=(1, 2),
                weight=0.4,
                tolerance=1,
                search_radius=2,
            )
            for i in range(3)
        ],
        dtype=np.float64,
    )
    np.testing.assert_allclose(bw_batch, bw_scalar, atol=1e-6)

    t_vis.support_probes = [
        SupportProbe(
            offset_rc=(0, 1), descriptor=curr_feats[:, 1, 2].clone(), weight=1.0
        ),
        SupportProbe(
            offset_rc=(-1, 0), descriptor=curr_feats[:, 0, 1].clone(), weight=0.5
        ),
    ]
    patch_mask = np.ones((4, 4), dtype=bool)
    sup_batch = scoring.support_scores_batch(
        t_vis,
        cand_rows,
        cand_cols,
        curr_feats,
        patch_mask,
        weight=0.6,
        mask_bonus=0.1,
    )
    sup_scalar = np.array(
        [
            scoring.support_score(
                t_vis,
                (int(cand_rows[i]), int(cand_cols[i])),
                curr_feats,
                patch_mask,
                weight=0.6,
                mask_bonus=0.1,
                normalized_feats=curr_feats,
            )
            for i in range(3)
        ],
        dtype=np.float64,
    )
    np.testing.assert_allclose(sup_batch, sup_scalar, atol=1e-6)

    # Two-wave assignment: visible wave-1 track claims (1, 1) before missed wave-2 track.
    tracks = {t_vis.key: t_vis, t_miss.key: t_miss}
    cands = {
        t_vis.key: [
            Candidate(
                rc=(1, 1), xy=(10.0, 10.0), score=0.7, similarity=0.7, descriptor=desc
            ),
            Candidate(
                rc=(1, 2), xy=(20.0, 10.0), score=0.4, similarity=0.4, descriptor=desc
            ),
        ],
        t_miss.key: [
            Candidate(
                rc=(1, 1), xy=(10.0, 10.0), score=0.95, similarity=0.95, descriptor=desc
            ),
            Candidate(
                rc=(2, 2), xy=(20.0, 20.0), score=0.5, similarity=0.5, descriptor=desc
            ),
        ],
    }
    for use_hungarian in (False, True):
        assigned = scoring.resolve_assignments(
            cands,
            use_hungarian=use_hungarian,
            is_secondary_fn=lambda k: scoring.is_secondary_assignment_track(tracks, k),
            track_cell_key_fn=lambda k, rc: scoring.track_cell_key(tracks, k, rc),
        )
        assert assigned[t_vis.key] is not None and assigned[t_vis.key].rc == (1, 1)
        assert assigned[t_miss.key] is not None and assigned[t_miss.key].rc == (2, 2)


def test_dino_geometry_helpers_direct() -> None:
    from annolid.tracking import dino_keypoint_geometry as geom
    from annolid.tracking.configuration import CutieDinoTrackerConfig
    from annolid.tracking.dino_keypoint_types import (
        Candidate,
        KeypointTrack,
        RefineRegion,
    )
    from annolid.tracking.domain import InstanceRegistry, KeypointState

    desc = torch.tensor([1.0, 0.0], dtype=torch.float32)
    t_left = KeypointTrack(
        key="m1::left_ear",
        storage_label="left_ear",
        instance_label="m1",
        display_label="left_ear",
        patch_rc=(1, 1),
        descriptor=desc,
        reference_descriptor=desc.clone(),
        last_position=(10.0, 20.0),
    )
    t_right = KeypointTrack(
        key="m1::right_ear",
        storage_label="right_ear",
        instance_label="m1",
        display_label="right_ear",
        patch_rc=(1, 3),
        descriptor=desc,
        reference_descriptor=desc.clone(),
        last_position=(30.0, 20.0),
    )
    tracks = {t_left.key: t_left, t_right.key: t_right}
    registry = InstanceRegistry()
    registry.register_keypoint(
        KeypointState(
            key=t_left.key, instance_label="m1", label="left_ear", x=10.0, y=20.0
        )
    )
    registry.register_keypoint(
        KeypointState(
            key=t_right.key, instance_label="m1", label="right_ear", x=30.0, y=20.0
        )
    )

    cfg = CutieDinoTrackerConfig(
        symmetry_penalty=0.5,
        tracking_constraint_max_velocity_px=15.0,
        tracking_enforce_skeletal_constraints=True,
        tracking_constraint_limb_std_multiplier=2.0,
    )
    geom.initialize_structural_refs(registry, tracks)
    geom.initialize_symmetry_refs(registry, tracks, cfg)

    assert t_left.struct_refs[t_right.key] == pytest.approx(20.0)
    assert t_left.symmetry_partner == t_right.key
    assert (
        geom.symmetry_penalty(t_left, (12.0, 20.0), penalty=0.5, is_fresh_start=False)
        == 0.0
    )
    assert (
        geom.symmetry_penalty(t_left, (28.0, 20.0), penalty=0.5, is_fresh_start=False)
        > 0.0
    )

    # Structural stretch & candidate filtering
    prev_pos = {t_left.key: (10.0, 20.0), t_right.key: (30.0, 20.0)}
    assert geom.skeletal_stretch_ratio(
        t_left, tracks, (10.0, 20.0), prev_pos
    ) == pytest.approx(0.0)
    assert geom.structural_penalty(
        t_left, tracks, (0.0, 20.0), prev_pos, weight=0.4, is_fresh_start=False
    ) == pytest.approx(0.2)

    near_cand = Candidate(
        rc=(1, 1), xy=(12.0, 20.0), score=0.8, similarity=0.8, descriptor=desc
    )
    far_cand = Candidate(
        rc=(1, 5), xy=(80.0, 20.0), score=0.95, similarity=0.95, descriptor=desc
    )
    filtered = geom.filter_candidates_by_tracking_constraints(
        t_left, tracks, [far_cand, near_cand], prev_pos, cfg
    )
    assert filtered == [near_cand]

    # Connected peak refinement stays on the seed component.
    logits = np.array([[0.1, 1.0, 0.92, 0.1, 0.99]], dtype=np.float32)
    rx, ry, conf = geom.refine_keypoint_xy_from_connected_peak(
        center_rc=(0, 1),
        fallback_xy=(10.0, 0.0),
        refine_region=RefineRegion(logits=logits, r_min=0, c_min=0),
        patch_centers_x=np.array([0.0, 10.0, 20.0, 30.0, 40.0], dtype=np.float32),
        patch_centers_y=np.array([0.0], dtype=np.float32),
        radius=2,
        drop=0.15,
        sigma=1.0,
        temperature=0.25,
    )
    assert 10.0 < rx < 20.0
    assert ry == pytest.approx(0.0)
    assert conf > 0.0


def test_dino_processor_helpers_and_monkeypatch_seam(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from annolid.tracking import dino_keypoint_processor as proc_mod
    from annolid.tracking import dino_keypoint_tracker as dkt
    from annolid.tracking.configuration import CutieDinoTrackerConfig

    # resolve_video_fps handles failing loader gracefully with debug logging.
    annolid_logger = logging.getLogger("annolid")
    prev_propagate = annolid_logger.propagate
    annolid_logger.propagate = True
    try:
        with caplog.at_level(logging.DEBUG, logger="annolid"):
            fps_bad = proc_mod.resolve_video_fps(
                SimpleNamespace(
                    get_fps=lambda: (_ for _ in ()).throw(ValueError("bad fps"))
                ),
                CutieDinoTrackerConfig(),
            )
    finally:
        annolid_logger.propagate = prev_propagate
    assert fps_bad == pytest.approx(30.0)
    assert any("Unable to read FPS" in rec.message for rec in caplog.records)

    assert proc_mod.resolve_video_fps(
        SimpleNamespace(get_fps=lambda: 60.0),
        CutieDinoTrackerConfig(),
    ) == pytest.approx(60.0)
    assert (
        proc_mod.build_keypoint_smoother(
            CutieDinoTrackerConfig(tracking_smoother_enable=False), fps=30.0
        )
        is None
    )
    smoother = proc_mod.build_keypoint_smoother(
        CutieDinoTrackerConfig(
            tracking_smoother_enable=True, tracking_smoother_mode="ema"
        ),
        fps=25.0,
    )
    assert smoother is not None

    # Monkeypatching symbols on dino_keypoint_tracker intercepts DinoKeypointVideoProcessor.
    created: dict[str, bool] = {}

    class _StubVideo:
        def __init__(self, _path: str) -> None:
            created["video"] = True

        def get_first_frame(self) -> np.ndarray:
            return np.zeros((16, 16, 3), dtype=np.uint8)

        def total_frames(self) -> int:
            return 5

        def get_fps(self) -> float:
            return 24.0

    class _StubMaskMgr:
        def __init__(self, *_a, **_kw) -> None:
            created["mask_mgr"] = True
            self.enabled = False

    class _StubTracker:
        def __init__(self, *_a, **_kw) -> None:
            created["tracker"] = True

    monkeypatch.setattr(dkt, "CV2Video", _StubVideo)
    monkeypatch.setattr(dkt, "CutieMaskManager", _StubMaskMgr)
    monkeypatch.setattr(dkt, "DinoKeypointTracker", _StubTracker)

    processor = proc_mod.DinoKeypointVideoProcessor(
        str(tmp_path / "clip.mp4"),
        result_folder=tmp_path / "out",
        model_name="dummy",
    )
    assert created == {"video": True, "mask_mgr": True, "tracker": True}
    assert processor.allows_force_terminate() is False


def _build_domain_parser(register_fn) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="annolid-run")
    sub = parser.add_subparsers(dest="command", required=True)
    register_fn(sub, resolve_handler=lambda name: name)
    return parser


def test_extracted_cli_domain_parser_builders_parse_representative_invocations() -> (
    None
):
    from annolid.engine.cli_commands import (
        parser_builders,
        parsers_agent_runtime,
        parsers_behavior,
        parsers_data_io,
        parsers_tracking_pose,
    )

    # 1. Behavior parser builder
    beh_parser = _build_domain_parser(parsers_behavior.register_behavior_subparsers)
    ns = beh_parser.parse_args(["time-budget", "events.csv", "--json"])
    assert ns.command == "time-budget"
    assert ns.events_csv == "events.csv"
    assert ns.json is True
    assert ns._handler == "_cmd_time_budget"

    ns_qc = beh_parser.parse_args(["behavior-qc", "events.csv", "--strict", "--json"])
    assert ns_qc.command == "behavior-qc"
    assert ns_qc.strict is True
    assert ns_qc._handler == "_cmd_behavior_qc"

    ns_rep = beh_parser.parse_args(
        ["report", "tracks.csv", "--events-csv", "events.csv", "--fps", "30", "--json"]
    )
    assert ns_rep.command == "report"
    assert ns_rep.source_path == "tracks.csv"
    assert ns_rep._handler == "_cmd_unified_report"

    # 2. Tracking & pose parser builder
    tp_parser = _build_domain_parser(
        parsers_tracking_pose.register_tracking_pose_subparsers
    )
    ns_kin = tp_parser.parse_args(["kinematics", "tracks.csv", "--fps", "30", "--json"])
    assert ns_kin.command == "kinematics"
    assert ns_kin.source_path == "tracks.csv"
    assert ns_kin._handler == "_cmd_kinematics"

    ns_tqc = tp_parser.parse_args(["track-qc", "tracks.csv", "--fps", "30", "--json"])
    assert ns_tqc.command == "track-qc"
    assert ns_tqc.input_path == "tracks.csv"
    assert ns_tqc._handler == "_cmd_track_qc"

    ns_ep = tp_parser.parse_args(
        ["eval-pose", "gt.json", "pred.json", "--gt-format", "coco", "--json"]
    )
    assert ns_ep.command == "eval-pose"
    assert ns_ep.gt_source == "gt.json"
    assert ns_ep.pred_source == "pred.json"
    assert ns_ep._handler == "_cmd_eval_pose"

    # 3. Data & IO parser builder
    dio_parser = _build_domain_parser(parsers_data_io.register_data_io_subparsers)
    ns_col = dio_parser.parse_args(
        ["collect-labels", "--source", "dir_a", "--dataset-root", "ds_out"]
    )
    assert ns_col.command == "collect-labels"
    assert ns_col.source == ["dir_a"]
    assert ns_col.dataset_root == "ds_out"
    assert ns_col._handler == "_cmd_collect_labels"

    ns_ip = dio_parser.parse_args(
        ["import-pose", "in.h5", "--format", "sleap", "--output-dir", "out"]
    )
    assert ns_ip.command == "import-pose"
    assert ns_ip.source == "in.h5"
    assert ns_ip._handler == "_cmd_import_pose"

    # 4. Agent & runtime parser builder
    ag_parser = _build_domain_parser(
        parsers_agent_runtime.register_agent_runtime_subparsers
    )
    ns_ag = ag_parser.parse_args(["agent", "--video", "demo.mp4", "--max-frames", "10"])
    assert ns_ag.command == "agent"
    assert ns_ag.video == "demo.mp4"
    assert ns_ag.max_frames == 10
    assert ns_ag._handler == "_cmd_agent"

    ns_cron = ag_parser.parse_args(
        ["agent-cron-add", "--name", "nightly", "--message", "ping", "--every", "60"]
    )
    assert ns_cron.command == "agent-cron-add"
    assert ns_cron.every == 60
    assert ns_cron._handler == "_cmd_agent_cron_add"

    # Root parser wires all 6 domains end-to-end with callable handlers.
    root_parser = parser_builders.build_root_parser()
    parsed = root_parser.parse_args(["behavior-qc", "events.csv"])
    assert parsed.command == "behavior-qc"
    assert callable(parsed._handler)
