"""Unit, scientific, interop, CLI, and lean-install tests for Keypoint-MoSeq."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import subprocess
import sys
import textwrap
import threading
import types

import numpy as np
import pytest

from annolid.annotation.pose_interop.deeplabcut import write_dlc_analysis_csv
from annolid.annotation.pose_interop.model import (
    PoseDataset,
    PoseFrame,
    PoseInstance,
    PosePoint,
)
from annolid.behavior.keypoint_moseq import (
    KeypointMoSeqConfig,
    KeypointMoSeqModel,
    KeypointRecording,
    align_egocentric,
    apply_moseq_model,
    calibrate_noise_from_pairs,
    clean_keypoint_outliers,
    compute_pc_pose_modes,
    fit_arhmm,
    fit_full_moseq,
    fit_keypoint_pca,
    infer_anterior_posterior_bodyparts,
    run_kappa_scan,
)
from annolid.behavior.keypoint_moseq_analysis import (
    MoSeqProjectResults,
    MoSeqRecordingResult,
    auto_suggest_syllable_names,
    build_moseq_df_rows,
    build_moseq_results,
    compute_syllable_stats,
    compute_syllable_trajectories,
    compute_syllable_transitions,
    load_external_kpms_results,
    merge_syllables_in_results,
    promote_syllables_to_events_csv,
    render_dendrogram_svg,
    render_transition_graph_svg,
    sanitize_recording_stem,
    save_results_bundle,
)
from annolid.behavior.keypoint_moseq_slds import (
    kalman_rts_smooth_pose_segmented,
    split_contiguous_segments,
)
from annolid.services.keypoint_moseq import (
    RecordingSpec,
    apply_keypoint_moseq_to_new,
    calibrate_keypoint_moseq_noise,
    detect_keypoint_moseq_backend,
    export_to_external_kpms_project,
    generate_keypoint_moseq_demo_dataset,
    import_external_kpms_project,
    load_recordings_from_index_csv,
    run_keypoint_moseq_analysis,
    run_keypoint_moseq_cli,
    run_keypoint_moseq_fit,
    run_keypoint_moseq_kappa_scan,
    run_keypoint_moseq_pca,
    setup_keypoint_moseq_project,
)


def test_config_yaml_round_trip_and_orientation_inference(tmp_path: Path) -> None:
    bps = (
        "nose",
        "left_ear",
        "right_ear",
        "neck",
        "mid_back",
        "left_hip",
        "right_hip",
        "tail_base",
    )
    ant, post = infer_anterior_posterior_bodyparts(bps)
    assert "nose" in ant
    assert "tail_base" in post or "left_hip" in post

    cfg = KeypointMoSeqConfig(
        bodyparts=bps,
        use_bodyparts=bps,
        anterior_bodyparts=ant,
        posterior_bodyparts=post,
        skeleton=(("nose", "neck"), ("neck", "mid_back"), ("mid_back", "tail_base")),
        fps=30.0,
        latent_dim=6,
        kappa=2500.0,
        num_states=15,
    )
    yaml_path = cfg.save_yaml(tmp_path / "config.yml")
    reloaded = KeypointMoSeqConfig.load_yaml(yaml_path)
    assert reloaded.bodyparts == bps
    assert reloaded.anterior_bodyparts == ant
    assert reloaded.posterior_bodyparts == post
    assert reloaded.latent_dim == 6
    assert reloaded.kappa == pytest.approx(2500.0)
    assert reloaded.num_states == 15


def test_noise_calibration_and_egocentric_invariance() -> None:
    confs = np.array([0.95, 0.85, 0.70, 0.50, 0.30, 0.15])
    errs = 10.0 ** (-1.1 * np.log10(confs) + 0.4)
    cal = calibrate_noise_from_pairs(confs, errs, target_error_px=8.0)
    assert cal.slope == pytest.approx(-1.1, abs=1e-3)
    assert cal.intercept == pytest.approx(0.4, abs=1e-3)
    assert cal.r_squared > 0.99
    assert 0.1 <= cal.suggested_conf_threshold <= 0.9

    # Rotational & translational invariance of egocentric alignment
    bps = ("nose", "left_ear", "right_ear", "tail_base")
    base = np.array([[20.0, 0.0], [10.0, 8.0], [10.0, -8.0], [-20.0, 0.0]])
    t_len = 40
    coords_a = np.repeat(base[None, :, :], t_len, axis=0)
    angle = 1.23
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    coords_b = (coords_a @ rot.T) + np.array([140.0, -85.0])
    confs_arr = np.ones((t_len, 4), dtype=np.float64)

    rec_a = KeypointRecording("a", bps, coords_a, confs_arr, np.arange(t_len), fps=30.0)
    rec_b = KeypointRecording("b", bps, coords_b, confs_arr, np.arange(t_len), fps=30.0)
    cfg = KeypointMoSeqConfig(
        bodyparts=bps,
        use_bodyparts=bps,
        anterior_bodyparts=("nose",),
        posterior_bodyparts=("tail_base",),
    )
    al_a = align_egocentric(rec_a, cfg)
    al_b = align_egocentric(rec_b, cfg)
    np.testing.assert_allclose(al_a.ego_coords, al_b.ego_coords, atol=1e-6)


def test_outlier_cleaning_detects_single_frame_jitter() -> None:
    t_len = 40
    coords = np.zeros((t_len, 3, 2), dtype=np.float64)
    coords[:, 0, 0] = 20.0
    coords[:, 1, 0] = 0.0
    coords[:, 2, 0] = -20.0
    confs = np.full((t_len, 3), 0.95, dtype=np.float64)
    coords[15, 0] = [220.0, -180.0]  # severe glitch even with high confidence
    coords[25, 2] = [np.nan, np.nan]
    confs[25, 2] = 0.0

    cleaned, weights, mask = clean_keypoint_outliers(
        coords, confs, conf_threshold=0.5, outlier_scale_factor=5.0
    )
    assert bool(mask[15, 0]) is True
    assert bool(mask[25, 2]) is True
    assert weights[15, 0] < 0.1
    assert np.all(np.isfinite(cleaned))
    assert abs(cleaned[15, 0, 0] - 20.0) < 1e-6


def test_end_to_end_demo_pca_kappa_fit_apply_analysis_and_interop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))

    demo = generate_keypoint_moseq_demo_dataset(
        tmp_path / "demo_data",
        num_per_group=2,
        frames_per_recording=180,
        fps=30.0,
        render_videos=True,
        seed=11,
    )
    loaded_specs = load_recordings_from_index_csv(demo.index_csv)
    assert len(loaded_specs) == 4
    assert {s.group for s in loaded_specs} == {"Control", "Treatment"}

    proj_dir = tmp_path / "kpms_proj"
    bundle = setup_keypoint_moseq_project(proj_dir, loaded_specs, default_fps=30.0)
    assert Path(bundle.config_path).is_file()
    assert Path(bundle.index_csv_path).is_file()

    # PCA & eigenposes
    pca = run_keypoint_moseq_pca(bundle)
    assert pca.recommended_latent_dim >= 2
    modes = compute_pc_pose_modes(pca, 0)
    assert modes["mean"].shape == (8, 2)
    assert not np.allclose(modes["plus"], modes["minus"])

    # Kappa scan monotonicity & cancellation
    bundle.config.latent_dim = pca.recommended_latent_dim
    bundle.config.num_states = 10
    kscan = run_keypoint_moseq_kappa_scan(
        bundle,
        pca,
        min_log10_kappa=0.0,
        max_log10_kappa=6.0,
        num_steps=4,
        target_duration_ms=400.0,
        scan_iters=8,
    )
    assert len(kscan.points) == 4
    assert kscan.points[-1].median_duration_ms >= kscan.points[0].median_duration_ms

    cancel_ev = threading.Event()
    cancel_ev.set()
    kscan_cancel = run_kappa_scan(
        bundle.aligned[:1], pca, bundle.config, num_steps=4, cancel_event=cancel_ev
    )
    assert kscan_cancel.cancelled is True

    # Full 2-stage AR-HMM + Student-t SLDS fit
    bundle.config.kappa = kscan.recommended_kappa
    bundle.config.ar_iters = 10
    bundle.config.full_iters = 10
    outcome = run_keypoint_moseq_fit(
        bundle, pca, model_name="demo_model", fit_full=True, reindex=True
    )
    assert Path(outcome.checkpoint_path).is_file()
    assert Path(outcome.artifacts["html_report"]).is_file()
    assert Path(outcome.artifacts["moseq_df_csv"]).is_file()
    assert Path(outcome.artifacts["stats_df_csv"]).is_file()
    assert Path(outcome.artifacts["dendrogram_svg"]).is_file()
    assert Path(outcome.artifacts["transition_graph_svg"]).is_file()

    # Check reindexing by descending usage
    pooled_stats = compute_syllable_stats(outcome.results, min_frequency=0.0)
    freqs = [r.frequency for r in pooled_stats]
    assert freqs == sorted(freqs, reverse=True)
    assert len(pooled_stats) >= 2

    # Check Student-t SLDS produced finite denoised poses & moseq_df rows
    moseq_rows = build_moseq_df_rows(outcome.results)
    assert len(moseq_rows) == 4 * 180

    # Analysis: trajectories, dendrogram cut, transitions, group comparisons, grid movies
    analysis = run_keypoint_moseq_analysis(
        outcome.results,
        output_dir=tmp_path / "analysis_out",
        config=bundle.config,
        min_frequency=0.01,
        render_grid_movies=True,
    )
    assert len(analysis.trajectories) >= 2
    assert len(analysis.dendrogram.ordered_syllables) == len(analysis.trajectories)
    clusters = analysis.dendrogram.cut_clusters(0.5)
    assert set(clusters.keys()) == set(analysis.dendrogram.syllables)
    assert analysis.transitions.probabilities.shape[0] == len(analysis.stats_pooled)
    assert len(analysis.comparisons) >= 2
    assert "<svg" in render_dendrogram_svg(analysis.dendrogram)
    assert "<svg" in render_transition_graph_svg(analysis.transitions)
    assert len(analysis.grid_movies) >= 1
    assert all(Path(p).is_file() for p in analysis.grid_movies.values())

    # NBO auto-naming, merging, and BORIS/Annolid events CSV promotion
    names = auto_suggest_syllable_names(outcome.results, min_frequency=0.01)
    assert len(names) >= 2
    outcome.results.syllable_labels = names
    events_csv = promote_syllables_to_events_csv(
        outcome.results, tmp_path / "events.csv"
    )
    with events_csv.open("r", encoding="utf-8") as fh:
        ev_rows = list(csv.DictReader(fh))
    assert len(ev_rows) >= 4
    assert set(ev_rows[0].keys()) == {
        "time",
        "subject",
        "behavior",
        "status",
        "comment",
    }

    syls = outcome.results.all_syllables()
    merged = merge_syllables_in_results(outcome.results, {syls[1]: syls[0]})
    assert syls[1] not in merged.all_syllables()

    # Apply saved checkpoint to a recording and verify JSON checkpoint round-trip
    reloaded_model = KeypointMoSeqModel.load_json(outcome.checkpoint_path)
    applied_direct = apply_moseq_model(reloaded_model, bundle.aligned[:1])
    assert bundle.aligned[0].name in applied_direct.syllables

    applied_svc = apply_keypoint_moseq_to_new(
        outcome.checkpoint_path, [loaded_specs[0]], tmp_path / "applied_out"
    )
    assert len(applied_svc.results.recordings) == 1

    # Import external results (both HDF5 if written, and CSV fallback)
    imp_res, imp_cfg = import_external_kpms_project(outcome.model_dir)
    assert len(imp_res.recordings) == 4
    assert imp_cfg is not None

    # Force CSV-only import path
    csv_only_dir = tmp_path / "csv_only_import"
    save_results_bundle(
        outcome.results, csv_only_dir, config=bundle.config, write_h5=False
    )
    imp_csv_res, _ = load_external_kpms_results(csv_only_dir)
    assert len(imp_csv_res.recordings) == 4

    # Export to official keypoint-moseq project folder
    exp = export_to_external_kpms_project(loaded_specs[:2], tmp_path / "official_kpms")
    assert Path(exp["config_yml"]).is_file()
    assert Path(exp["runner_script"]).is_file()
    assert int(exp["exported_count"]) == 2


def test_keypoint_moseq_cli_demo_and_actions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    rc = run_keypoint_moseq_cli(
        action="demo",
        output_dir=str(tmp_path / "cli_demo"),
        num_states=8,
        ar_iters=6,
        full_iters=6,
        json_stdout=True,
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["action"] == "demo"
    assert Path(payload["checkpoint"]).is_file()

    # Test apply via CLI
    demo_index = Path(payload["demo_root"]) / "index.csv"
    rc_apply = run_keypoint_moseq_cli(
        action="apply",
        index_csv=str(demo_index),
        checkpoint=payload["checkpoint"],
        output_dir=str(tmp_path / "cli_applied"),
        events_csv_out=str(tmp_path / "cli_events.csv"),
        json_stdout=True,
    )
    assert rc_apply == 0
    assert (tmp_path / "cli_events.csv").is_file()


def test_keypoint_moseq_lean_imports_without_optional_extras() -> None:
    """All Keypoint-MoSeq engine, analysis, service, and GUI modules import without optional ML/scientific extras."""
    backend = detect_keypoint_moseq_backend()
    assert backend.native_available is True

    probe = textwrap.dedent(
        """
        import importlib
        import importlib.abc
        import os
        import sys

        os.environ["QT_QPA_PLATFORM"] = "offscreen"

        BLOCKED = {
            "torch", "torchvision", "ultralytics", "matplotlib", "scipy",
            "sklearn", "skimage", "h5py", "jax", "keypoint_moseq", "pandas",
        }

        class Blocker(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                root = fullname.split(".", 1)[0]
                if root in BLOCKED:
                    raise ModuleNotFoundError(f"Blocked optional dep: {fullname}", name=fullname)
                return None

        sys.meta_path.insert(0, Blocker())

        for mod in (
            "annolid.behavior.keypoint_moseq_slds",
            "annolid.behavior.keypoint_moseq",
            "annolid.behavior.keypoint_moseq_analysis",
            "annolid.services.keypoint_moseq",
            "annolid.gui.widgets.keypoint_moseq_charts",
            "annolid.gui.widgets.keypoint_moseq_dialog",
        ):
            importlib.import_module(mod)
        print("KPMS_LEAN_OK")
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert "KPMS_LEAN_OK" in proc.stdout


def test_gap_aware_segmentation_prevents_cross_gap_bleed() -> None:
    frames = np.concatenate([np.arange(0, 40), np.arange(500, 540)]).astype(np.int64)
    assert split_contiguous_segments(frames) == [(0, 40), (40, 80)]

    # Kalman/RTS smoother must not bleed state across a large frame gap
    obs = np.zeros((80, 2, 2), dtype=np.float64)
    obs[:40] = -100.0
    obs[40:] = 100.0
    ego_flat = obs.reshape(80, 4)
    prec_flat = np.full((80, 4), 0.1, dtype=np.float64)
    states = np.zeros((80,), dtype=np.int64)
    pca_mean = np.zeros((4,), dtype=np.float64)
    pca_basis = np.eye(4, 2, dtype=np.float64)
    # Strongly persistent AR(1) (A = 0.99 I, b = 0, tiny Q = 1e-3 I) would heavily smooth
    # across t=39 -> t=40 if gap segmentation were broken.
    ar_weights = np.zeros((1, 3, 2), dtype=np.float64)
    ar_weights[0, :2, :2] = 0.99 * np.eye(2)
    ar_covs = 1e-3 * np.eye(2, dtype=np.float64)[None, :, :]
    x_prev = np.concatenate([np.full((40, 2), -100.0), np.full((40, 2), 100.0)], axis=0)
    smoothed = kalman_rts_smooth_pose_segmented(
        ego_flat=ego_flat,
        obs_precision_flat=prec_flat,
        states=states,
        frames=frames,
        pca_mean=pca_mean,
        pca_basis=pca_basis,
        ar_weights_pose=ar_weights,
        ar_covs_pose=ar_covs,
        x_prev=x_prev,
        nlags=1,
    )
    smoothed_seg0 = kalman_rts_smooth_pose_segmented(
        ego_flat=ego_flat[:40],
        obs_precision_flat=prec_flat[:40],
        states=states[:40],
        frames=frames[:40],
        pca_mean=pca_mean,
        pca_basis=pca_basis,
        ar_weights_pose=ar_weights,
        ar_covs_pose=ar_covs,
        x_prev=x_prev[:40],
        nlags=1,
    )
    smoothed_seg1 = kalman_rts_smooth_pose_segmented(
        ego_flat=ego_flat[40:],
        obs_precision_flat=prec_flat[40:],
        states=states[40:],
        frames=frames[40:],
        pca_mean=pca_mean,
        pca_basis=pca_basis,
        ar_weights_pose=ar_weights,
        ar_covs_pose=ar_covs,
        x_prev=x_prev[40:],
        nlags=1,
    )
    np.testing.assert_allclose(smoothed[:40], smoothed_seg0, atol=1e-10)
    np.testing.assert_allclose(smoothed[40:], smoothed_seg1, atol=1e-10)
    assert float(np.mean(smoothed[39])) < -50.0
    assert float(np.mean(smoothed[40])) > 50.0

    # Transitions and moseq_df onsets must split cleanly across frame gaps
    rec = MoSeqRecordingResult(
        name="gapped",
        group="Control",
        fps=30.0,
        frames=frames,
        syllable=np.concatenate(
            [np.zeros(40, dtype=np.int64), np.ones(40, dtype=np.int64)]
        ),
        latent_state=np.zeros((80, 2), dtype=np.float64),
        centroid=np.zeros((80, 2), dtype=np.float64),
        heading=np.zeros((80,), dtype=np.float64),
        linear_velocity=np.zeros((80,), dtype=np.float64),
        angular_velocity=np.zeros((80,), dtype=np.float64),
        ego_coords=obs.copy(),
    )
    proj_res = MoSeqProjectResults(
        bodyparts=("nose", "tail_base"),
        skeleton=(("nose", "tail_base"),),
        recordings={"gapped": rec},
    )
    trans = compute_syllable_transitions(proj_res)
    assert float(np.sum(trans.counts)) == 0.0

    # Same syllable across a gap must still trigger a new onset/bout_id in moseq_df
    rec_same = MoSeqRecordingResult(
        name="gapped_same",
        group="Control",
        fps=30.0,
        frames=frames,
        syllable=np.zeros(80, dtype=np.int64),
        latent_state=np.zeros((80, 2), dtype=np.float64),
        centroid=np.zeros((80, 2), dtype=np.float64),
        heading=np.zeros((80,), dtype=np.float64),
        linear_velocity=np.zeros((80,), dtype=np.float64),
        angular_velocity=np.zeros((80,), dtype=np.float64),
        ego_coords=obs.copy(),
    )
    rows = build_moseq_df_rows(
        MoSeqProjectResults(
            bodyparts=("nose", "tail_base"),
            skeleton=(),
            recordings={"gapped_same": rec_same},
        )
    )
    assert rows[40]["onset"] == 1
    assert rows[40]["bout_id"] == 2

    # Onset trajectories must not cross the gap back into segment 0
    profs = compute_syllable_trajectories(proj_res, pre_frames=5, post_frames=5)
    assert float(np.min(profs[1].median_pose)) > 90.0


def test_degenerate_constant_pose_no_linalg_error_or_nans() -> None:
    bps = ("nose", "left_ear", "right_ear", "tail_base")
    base = np.array([[20.0, 0.0], [10.0, 6.0], [10.0, -6.0], [-20.0, 0.0]])
    t_len = 80
    coords = np.repeat(base[None, :, :], t_len, axis=0)
    confs = np.ones((t_len, 4), dtype=np.float64)
    rec = KeypointRecording("const", bps, coords, confs, np.arange(t_len), fps=30.0)
    cfg = KeypointMoSeqConfig(
        bodyparts=bps,
        use_bodyparts=bps,
        anterior_bodyparts=("nose",),
        posterior_bodyparts=("tail_base",),
        latent_dim=3,
        num_states=4,
        ar_iters=5,
        full_iters=5,
    )
    aligned = [align_egocentric(rec, cfg)]
    pca = fit_keypoint_pca(aligned)
    ar_fit = fit_arhmm(aligned, pca, cfg)
    full_fit = fit_full_moseq(aligned, pca, cfg, ar_result=ar_fit)
    applied = apply_moseq_model(full_fit.model, aligned)

    assert np.all(np.isfinite(full_fit.latent_states["const"]))
    assert np.all(np.isfinite(full_fit.denoised_ego_coords["const"]))
    assert np.all(np.isfinite(full_fit.model.ar_covs))
    assert np.all(np.isfinite(applied.latent_states["const"]))
    assert applied.syllables["const"].shape == (t_len,)


def test_3d_keypoint_pipeline_and_csv_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    bps = ("nose", "left_ear", "right_ear", "mid_back", "tail_base")
    t_len = 120
    base = np.array(
        [
            [24.0, 0.0, 4.0],
            [12.0, 7.0, 3.0],
            [12.0, -7.0, 3.0],
            [0.0, 0.0, 2.0],
            [-22.0, 0.0, 1.0],
        ]
    )
    coords = np.repeat(base[None, :, :], t_len, axis=0)
    t_arr = np.linspace(0.0, 6.0 * np.pi, t_len)
    coords[:, :, 2] += 15.0 * np.sin(t_arr)[:, None]
    coords[:, 0, 2] += 8.0 * (np.arange(t_len) >= 60)
    coords += rng.normal(0.0, 0.4, size=coords.shape)
    confs = np.full((t_len, 5), 0.95, dtype=np.float64)

    rec = KeypointRecording("mouse_3d", bps, coords, confs, np.arange(t_len), fps=30.0)
    cfg = KeypointMoSeqConfig(
        bodyparts=bps,
        use_bodyparts=bps,
        anterior_bodyparts=("nose",),
        posterior_bodyparts=("tail_base",),
        latent_dim=4,
        num_states=5,
        ar_iters=6,
        full_iters=6,
    )
    aligned = [align_egocentric(rec, cfg)]
    assert aligned[0].ego_coords.shape == (t_len, 5, 3)
    assert aligned[0].centroid.shape == (t_len, 3)

    pca = fit_keypoint_pca(aligned)
    fit_res = fit_full_moseq(aligned, pca, cfg)
    res = build_moseq_results(aligned, fit_res, config=cfg)
    rows = build_moseq_df_rows(res)
    assert "centroid_z" in rows[0]

    out_dir = tmp_path / "out_3d"
    save_results_bundle(res, out_dir, config=cfg, write_h5=False)
    reloaded, _ = load_external_kpms_results(out_dir)
    assert reloaded.recordings["mouse_3d"].centroid.shape == (t_len, 3)
    np.testing.assert_allclose(
        reloaded.recordings["mouse_3d"].centroid[:, 2],
        res.recordings["mouse_3d"].centroid[:, 2],
        atol=1e-3,
    )


def test_noise_calibration_from_pose_datasets_and_weighted_alignment(
    tmp_path: Path,
) -> None:
    bps = ["nose", "left_ear", "right_ear", "tail_base"]
    base = np.array([[20.0, 0.0], [10.0, 6.0], [10.0, -6.0], [-20.0, 0.0]])
    gt_frames: list[PoseFrame] = []
    pred_frames: list[PoseFrame] = []
    conf_levels = [0.95, 0.80, 0.60, 0.40, 0.25, 0.15]
    for i in range(60):
        c = conf_levels[i % len(conf_levels)]
        err_px = 10.0 ** (-1.0 * np.log10(c) + 0.35)
        gt_pts = {
            bp: PosePoint(x=float(base[k, 0]), y=float(base[k, 1]), score=1.0)
            for k, bp in enumerate(bps)
        }
        pred_pts = {
            bp: PosePoint(x=float(base[k, 0] + err_px), y=float(base[k, 1]), score=c)
            for k, bp in enumerate(bps)
        }
        gt_frames.append(
            PoseFrame(
                frame_index=i,
                instances=[PoseInstance(instance_name="m1", keypoints=gt_pts)],
            )
        )
        pred_frames.append(
            PoseFrame(
                frame_index=i,
                instances=[PoseInstance(instance_name="m1", keypoints=pred_pts)],
            )
        )

    gt_csv = tmp_path / "gt_dlc.csv"
    pred_csv = tmp_path / "pred_dlc.csv"
    write_dlc_analysis_csv(PoseDataset(keypoints=bps, frames=gt_frames), gt_csv)
    write_dlc_analysis_csv(PoseDataset(keypoints=bps, frames=pred_frames), pred_csv)

    cal = calibrate_keypoint_moseq_noise(gt_csv, pred_csv, target_error_px=8.0)
    assert cal.n_points == 60 * 4
    assert cal.slope == pytest.approx(-1.0, abs=0.05)
    assert cal.intercept == pytest.approx(0.35, abs=0.05)
    assert cal.r_squared > 0.99

    # Verify error_slope/error_intercept materially affect obs_weights
    coords = np.repeat(base[None, :, :], 30, axis=0)
    confs = np.full((30, 4), 0.95, dtype=np.float64)
    confs[:, 0] = 0.20
    rec = KeypointRecording("w_test", tuple(bps), coords, confs, np.arange(30))
    cfg_flat = KeypointMoSeqConfig(
        bodyparts=tuple(bps),
        use_bodyparts=tuple(bps),
        anterior_bodyparts=("nose",),
        posterior_bodyparts=("tail_base",),
        conf_threshold=0.1,
        error_slope=0.0,
        error_intercept=0.0,
    )
    cfg_steep = KeypointMoSeqConfig(
        bodyparts=tuple(bps),
        use_bodyparts=tuple(bps),
        anterior_bodyparts=("nose",),
        posterior_bodyparts=("tail_base",),
        conf_threshold=0.1,
        error_slope=-1.5,
        error_intercept=0.5,
    )
    al_flat = align_egocentric(rec, cfg_flat)
    al_steep = align_egocentric(rec, cfg_steep)
    assert float(np.mean(al_steep.obs_weights[:, 0])) < float(
        np.mean(al_flat.obs_weights[:, 0])
    )


def test_apply_model_bodypart_reordering_and_missing_bodypart_error() -> None:
    rng = np.random.default_rng(19)
    bps = ("nose", "left_ear", "right_ear", "tail_base")
    base = np.array([[22.0, 0.0], [11.0, 7.0], [11.0, -7.0], [-22.0, 0.0]])
    t_len = 80
    coords = np.repeat(base[None, :, :], t_len, axis=0) + rng.normal(
        0.0, 1.2, size=(t_len, 4, 2)
    )
    confs = np.full((t_len, 4), 0.95, dtype=np.float64)
    rec = KeypointRecording("orig", bps, coords, confs, np.arange(t_len), fps=30.0)
    cfg = KeypointMoSeqConfig(
        bodyparts=bps,
        use_bodyparts=bps,
        anterior_bodyparts=("nose",),
        posterior_bodyparts=("tail_base",),
        latent_dim=3,
        num_states=4,
        ar_iters=6,
        full_iters=6,
    )
    al = align_egocentric(rec, cfg)
    pca = fit_keypoint_pca([al])
    fit_res = fit_full_moseq([al], pca, cfg)

    # Reordered bodyparts must align and infer identically
    perm = [3, 2, 0, 1]
    bps_perm = tuple(bps[i] for i in perm)
    rec_perm = KeypointRecording(
        "perm", bps_perm, coords[:, perm, :], confs[:, perm], np.arange(t_len), fps=30.0
    )
    al_perm = align_egocentric(rec_perm, cfg, strict_bodyparts=True)
    app_orig = apply_moseq_model(fit_res.model, [al])
    app_perm = apply_moseq_model(fit_res.model, [al_perm])
    np.testing.assert_array_equal(
        app_orig.syllables["orig"], app_perm.syllables["perm"]
    )

    # Missing required bodypart must raise clear ValueError
    rec_missing = KeypointRecording(
        "missing",
        ("left_ear", "right_ear", "tail_base"),
        coords[:, 1:, :],
        confs[:, 1:],
        np.arange(t_len),
        fps=30.0,
    )
    with pytest.raises(ValueError, match="missing required model bodypart"):
        align_egocentric(rec_missing, cfg, strict_bodyparts=True)


def test_path_traversal_collision_sanitization_and_malformed_h5(
    tmp_path: Path,
) -> None:
    used: set[str] = set()
    stems = [
        sanitize_recording_stem("../escape", used),
        sanitize_recording_stem("sub/rec", used),
        sanitize_recording_stem("sub_rec", used),
    ]
    assert len(set(stems)) == 3
    assert all("/" not in s and ".." not in s for s in stems)

    def _mk(name: str) -> MoSeqRecordingResult:
        t_len = 25
        return MoSeqRecordingResult(
            name=name,
            group="Control",
            fps=30.0,
            frames=np.arange(t_len, dtype=np.int64),
            syllable=np.zeros(t_len, dtype=np.int64),
            latent_state=np.zeros((t_len, 2), dtype=np.float64),
            centroid=np.zeros((t_len, 2), dtype=np.float64),
            heading=np.zeros((t_len,), dtype=np.float64),
            linear_velocity=np.zeros((t_len,), dtype=np.float64),
            angular_velocity=np.zeros((t_len,), dtype=np.float64),
        )

    res = MoSeqProjectResults(
        bodyparts=("nose", "tail_base"),
        skeleton=(),
        recordings={
            "../escape": _mk("../escape"),
            "sub/rec": _mk("sub/rec"),
            "sub_rec": _mk("sub_rec"),
        },
    )
    out_dir = tmp_path / "safe_bundle"
    save_results_bundle(res, out_dir, write_h5=False)
    written_csvs = sorted((out_dir / "results").glob("*.csv"))
    assert len(written_csvs) == 3
    assert not (out_dir / "escape.csv").exists()
    assert not (tmp_path / "escape.csv").exists()

    reloaded_csv, _ = load_external_kpms_results(out_dir)
    assert len(reloaded_csv.recordings) == 3

    # Also verify export_to_external_kpms_project sanitizes adversarial recording names
    demo = generate_keypoint_moseq_demo_dataset(
        tmp_path / "demo_adv", num_per_group=1, frames_per_recording=40, fps=30.0
    )
    adv_specs = [
        RecordingSpec(
            source=demo.specs[0].source, name="../escape", group="Control", fps=30.0
        ),
        RecordingSpec(
            source=demo.specs[1].source, name="a/b", group="Treatment", fps=30.0
        ),
        RecordingSpec(
            source=demo.specs[1].source, name="a_b", group="Treatment", fps=30.0
        ),
    ]
    exp = export_to_external_kpms_project(adv_specs, tmp_path / "kpms_adv_exp")
    dlc_csvs = list((Path(exp["dlc_keypoints_dir"])).glob("*.csv"))
    assert len(dlc_csvs) == 3
    assert not (tmp_path / "kpms_adv_exp" / "escape.csv").exists()
    script_txt = Path(exp["runner_script"]).read_text(encoding="utf-8")
    assert "start_iter=" in script_txt
    assert "kpms.load_checkpoint(project_dir, model_name)" in script_txt
    compile(script_txt, exp["runner_script"], "exec")

    # Verify malformed HDF5 (empty group + NaN centroid/heading) loads cleanly if h5py installed
    try:
        import h5py
    except ImportError:
        return
    h5_path = tmp_path / "malformed.h5"
    with h5py.File(str(h5_path), "w") as hf:
        hf.create_dataset("top_level_noise", data=np.array([1, 2, 3]))
        g_empty = hf.create_group("empty_rec")
        g_empty.create_dataset("syllable", data=np.array([], dtype=np.int64))
        g_ok = hf.create_group("ok_rec")
        g_ok.create_dataset("syllable", data=np.array([0, 0, 1, 1], dtype=np.int64))
        g_ok.create_dataset(
            "centroid",
            data=np.array(
                [[0.0, 0.0], [np.nan, 1.0], [2.0, np.inf], [3.0, 3.0]], dtype=np.float64
            ),
        )
        g_ok.create_dataset(
            "heading", data=np.array([0.0, np.nan, 0.2, 0.3], dtype=np.float64)
        )
    imp_h5, _ = load_external_kpms_results(h5_path)
    assert list(imp_h5.recordings.keys()) == ["ok_rec"]
    assert np.all(np.isfinite(imp_h5.recordings["ok_rec"].centroid))
    assert np.all(np.isfinite(imp_h5.recordings["ok_rec"].linear_velocity))


def test_official_kpms_adapter_full_workflow_sequence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    demo = generate_keypoint_moseq_demo_dataset(
        tmp_path / "demo_kpms_mock", num_per_group=1, frames_per_recording=60, fps=30.0
    )
    bundle = setup_keypoint_moseq_project(
        tmp_path / "proj_kpms_mock", demo.specs, default_fps=30.0
    )
    bundle.config.ar_iters = 7
    bundle.config.full_iters = 9
    pca = run_keypoint_moseq_pca(bundle)

    calls: list[tuple[str, dict]] = []
    forbidden_keys = {"fitting", "error_prior", "outlier_scale_factor"}

    def _assert_clean_cfg(kw: dict) -> None:
        leaked = forbidden_keys.intersection(kw.keys())
        assert not leaked, f"Annolid-only keys leaked to official kpms: {leaked}"

    fake_kpms = types.ModuleType("keypoint_moseq")

    def format_data(coords, confs, **kw):
        _assert_clean_cfg(kw)
        calls.append(("format_data", {"names": sorted(coords.keys())}))
        return {"Y": coords, "conf": confs}, {"names": list(coords.keys())}

    def fit_pca(**kw):
        _assert_clean_cfg(kw)
        calls.append(("fit_pca", {}))
        return {"pca_obj": True}

    def save_pca(pca_obj, project_dir):
        calls.append(("save_pca", {"project_dir": project_dir}))

    def init_model(data, pca=None, metadata=None, **kw):
        _assert_clean_cfg(kw)
        assert pca is not None
        assert metadata is not None
        calls.append(("init_model", {}))
        return {"stage": "init", "reindexed": False}

    def fit_model(
        model,
        data,
        metadata,
        project_dir,
        model_name="m",
        ar_only=False,
        start_iter=0,
        num_iters=10,
        generate_progress_plots=True,
        **kw,
    ):
        _assert_clean_cfg(kw)
        calls.append(
            (
                "fit_model",
                {
                    "ar_only": ar_only,
                    "start_iter": start_iter,
                    "num_iters": num_iters,
                    "plots": generate_progress_plots,
                },
            )
        )
        return {"stage": "ar" if ar_only else "full", "reindexed": False}, model_name

    def reindex_syllables_in_checkpoint(project_dir, model_name):
        calls.append(("reindex", {"model_name": model_name}))

    def load_checkpoint(project_dir, model_name):
        calls.append(("load_checkpoint", {"model_name": model_name}))
        return (
            {"stage": "full", "reindexed": True},
            {"Y": {}},
            {"names": [r.name for r in bundle.aligned]},
            16,
        )

    def extract_results(model, metadata, project_dir, model_name):
        assert model.get("reindexed") is True, (
            "extract_results received stale pre-reindex model!"
        )
        calls.append(("extract_results", {"model_name": model_name}))
        return {
            r.name: {
                "syllable": np.arange(r.ego_coords.shape[0], dtype=np.int64) % 3,
                "centroid": r.centroid,
                "heading": r.heading,
                "latent_state": np.zeros((r.ego_coords.shape[0], 3), dtype=np.float64),
            }
            for r in bundle.aligned
        }

    def save_results_as_csv(raw_results, project_dir, model_name):
        calls.append(("save_results_as_csv", {"model_name": model_name}))
        res_dir = Path(project_dir) / model_name / "results"
        res_dir.mkdir(parents=True, exist_ok=True)
        for rname, payload in raw_results.items():
            p = res_dir / f"{rname}.csv"
            with p.open("w", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(
                    [
                        "frame",
                        "syllable",
                        "centroid_x",
                        "centroid_y",
                        "heading",
                        "latent_state_0",
                        "latent_state_1",
                    ]
                )
                for i in range(len(payload["syllable"])):
                    w.writerow(
                        [
                            i,
                            int(payload["syllable"][i]),
                            float(payload["centroid"][i, 0]),
                            float(payload["centroid"][i, 1]),
                            float(payload["heading"][i]),
                            0.1,
                            -0.1,
                        ]
                    )

    fake_kpms.format_data = format_data
    fake_kpms.fit_pca = fit_pca
    fake_kpms.save_pca = save_pca
    fake_kpms.init_model = init_model
    fake_kpms.fit_model = fit_model
    fake_kpms.reindex_syllables_in_checkpoint = reindex_syllables_in_checkpoint
    fake_kpms.load_checkpoint = load_checkpoint
    fake_kpms.extract_results = extract_results
    fake_kpms.save_results_as_csv = save_results_as_csv

    monkeypatch.setitem(sys.modules, "keypoint_moseq", fake_kpms)

    outcome = run_keypoint_moseq_fit(
        bundle,
        pca,
        model_name="official_run",
        engine="kpms",
        fit_full=True,
        reindex=True,
    )
    assert [c[0] for c in calls] == [
        "format_data",
        "fit_pca",
        "save_pca",
        "init_model",
        "fit_model",
        "fit_model",
        "reindex",
        "load_checkpoint",
        "extract_results",
        "save_results_as_csv",
    ]
    assert calls[4][1] == {
        "ar_only": True,
        "start_iter": 0,
        "num_iters": 7,
        "plots": False,
    }
    assert calls[5][1] == {
        "ar_only": False,
        "start_iter": 7,
        "num_iters": 9,
        "plots": False,
    }
    assert outcome.engine == "kpms"
    assert Path(outcome.artifacts["html_report"]).is_file()
    # Ego coords from bundle.aligned must be hydrated onto imported KPMS recordings
    for rec in outcome.results.recordings.values():
        assert rec.ego_coords is not None
