from __future__ import annotations

import math
import subprocess
import sys

import cv2
import numpy as np
import pytest

from annolid.sim2real import (
    ADTS_REGIME_SCENARIOS,
    MOUSE_ARENAS,
    MOUSE_COAT_MODES,
    MOUSE_COAT_PAIRS,
    MOUSE_SCENARIOS,
    SimDatasetConfig,
    UnlabeledInstanceObservation,
    VideoEnvironmentProfile,
    apply_bidirectional_temporal_polarity_lock,
    apply_environment_photometry,
    build_adts_dataset_plan,
    diagnose_unlabeled_failure_regimes,
    extract_unlabeled_silhouette_features,
    match_foreground_and_composite,
    summarize_adts_plan,
)
from annolid.sim2real.active_twin import ActiveTwinDiagnosis


def test_digital_twin_v4_catalog_and_config_roundtrip() -> None:
    assert "morris_water_maze" in MOUSE_ARENAS
    assert "enriched_habitat" in MOUSE_ARENAS
    assert "agouti_pair" in MOUSE_COAT_PAIRS
    assert {"gaussian", "hybrid", "cones"} == set(MOUSE_COAT_MODES)
    for sc in (
        "face_wash_groom",
        "wall_rear_explore",
        "sharp_turn_pivot",
        "trimouse_identical_huddle",
        "bright_bedding_groom",
    ):
        assert sc in MOUSE_SCENARIOS

    cfg = SimDatasetConfig(
        arena="enriched_habitat",
        coat_pair="agouti_pair",
        coat_mode="gaussian",
        codec_artifact_prob=0.35,
        scenarios=["face_wash_groom", "bright_bedding_groom"],
    )
    restored = SimDatasetConfig.from_dict(cfg.to_dict())
    assert restored.coat_mode == "gaussian"
    assert restored.codec_artifact_prob == 0.35
    assert restored.coat_pair == "agouti_pair"


def test_extract_unlabeled_silhouette_features_distinguishes_curled_bright_and_huddle() -> (
    None
):
    h, w = 160, 200
    bg = np.full((h, w, 3), 205, dtype=np.uint8)

    # Compact bright mouse near top-left border + close partner
    m1 = np.zeros((h, w), dtype=bool)
    cv2.circle(m1.view(np.uint8), (34, 34), 22, 1, -1)
    bg[m1] = (218, 218, 218)

    m2 = np.zeros((h, w), dtype=bool)
    cv2.ellipse(m2.view(np.uint8), (70, 42), (10, 34), 0, 0, 360, 1, -1)
    bg[m2] = (35, 35, 38)

    f1 = extract_unlabeled_silhouette_features(m1, bg, other_masks=[m2])
    f2 = extract_unlabeled_silhouette_features(m2, bg, other_masks=[m1])

    assert f1["compactness"] > 0.78
    assert f1["aspect_ratio"] < 1.20
    assert f1["fg_luminance"] > 200.0
    assert f1["fg_bg_contrast"] < 0.15
    assert f1["min_partner_distance_norm"] < 1.2
    assert f1["subject_count"] == 2

    assert f2["aspect_ratio"] > 2.4
    assert f2["fg_luminance"] < 55.0
    assert f2["fg_bg_contrast"] > 0.50


def test_adts_diagnoses_bright_curled_failures_and_preserves_exact_iso_budget() -> None:
    # Unlabeled real observations with high entropy concentrated on compact white mice
    obs = [
        UnlabeledInstanceObservation(
            entropy=0.36,
            compactness=0.78,
            aspect_ratio=1.22,
            min_partner_distance_norm=0.75,
            fg_luminance=196.0,
            bg_luminance=182.0,
            fg_bg_contrast=0.06,
            border_proximity=0.1,
            subject_count=2,
        )
        for _ in range(12)
    ] + [
        UnlabeledInstanceObservation(
            entropy=0.07,
            compactness=0.38,
            aspect_ratio=2.35,
            min_partner_distance_norm=3.2,
            fg_luminance=42.0,
            bg_luminance=175.0,
            fg_bg_contrast=0.52,
            border_proximity=0.0,
            subject_count=2,
        )
        for _ in range(18)
    ]

    diag = diagnose_unlabeled_failure_regimes(obs, entropy_threshold=0.18)
    assert diag.total_instances == 30
    assert diag.flagged_instances == 12
    assert diag.recommended_coat_pair == "balbc_pair"
    assert diag.bright_coat_failure_rate == 1.0
    assert diag.curled_failure_rate == 1.0
    assert diag.regime_weights["curled_groom"] > diag.regime_weights["arena_explore"]
    assert (
        diag.regime_weights["bright_bedding_groom"]
        > diag.regime_weights["arena_explore"]
    )
    assert set(diag.regime_weights.keys()) == set(ADTS_REGIME_SCENARIOS)

    base_cfg = SimDatasetConfig(
        arena="home_cage",
        camera_view="home-cage-top",
        export_level="semantic_parts",
        coat_mode="gaussian",
        seed=2026,
    )
    for budget in (24, 96, 160):
        plan = build_adts_dataset_plan(
            diag, base_cfg, total_frames=budget, diversity_floor=0.20
        )
        summary = summarize_adts_plan(plan)
        assert summary["total_frames"] == budget
        assert "curled_groom" in summary["frames_by_scenario"]
        assert "bright_bedding_groom" in summary["frames_by_scenario"]
        assert "balbc_pair" in summary["coat_pairs"]


def test_adts_scales_to_trimouse_identical_dark_coat() -> None:
    obs = [
        UnlabeledInstanceObservation(
            entropy=0.34,
            compactness=0.58,
            aspect_ratio=1.55,
            min_partner_distance_norm=0.70,
            fg_luminance=38.0,
            bg_luminance=62.0,
            fg_bg_contrast=0.10,
            subject_count=3,
        )
        for _ in range(9)
    ]
    diag = diagnose_unlabeled_failure_regimes(obs, entropy_threshold=0.18)
    assert diag.recommended_subject_count == 3
    assert diag.recommended_coat_pair == "c57_pair"
    assert diag.regime_weights["trimouse_identical_huddle"] > 0.25

    plan = build_adts_dataset_plan(diag, SimDatasetConfig(), total_frames=60)
    tri_batches = [c for c in plan if "trimouse_identical_huddle" in c.scenarios]
    assert len(tri_batches) == 1
    assert tri_batches[0].mouse_subject_count == 3
    assert tri_batches[0].coat_pair == "c57_pair"


def test_bidirectional_temporal_polarity_lock_fixes_inverted_curled_frames() -> None:
    h, w = 64, 64
    mask = np.zeros((h, w), dtype=bool)
    cv2.ellipse(mask.view(np.uint8), (32, 32), (18, 12), 0, 0, 360, 1, -1)

    def _make_probs(facing_right: bool) -> np.ndarray:
        probs = np.zeros((6, h, w), dtype=np.float32)
        probs[0, ~mask] = 1.0
        ys, xs = np.nonzero(mask)
        if facing_right:
            ant = xs >= 38
            post = xs <= 22
        else:
            ant = xs <= 26
            post = xs >= 42
        torso = (~ant) & (~post)
        probs[1, ys[ant], xs[ant]] = 0.80
        probs[2, ys[ant], xs[ant]] = 0.20
        probs[4, ys[torso], xs[torso]] = 1.0
        probs[5, ys[post], xs[post]] = 1.0
        return probs

    # Frames 0, 1, 4, 5 are low-entropy anchors facing +x; frames 2 & 3 are high-entropy
    # curled frames accidentally flipped 180 deg (-x).
    probs_seq = [
        _make_probs(True),
        _make_probs(True),
        _make_probs(False),
        _make_probs(False),
        _make_probs(True),
        _make_probs(True),
    ]
    masks_seq = [mask.copy() for _ in range(6)]
    ent_seq = [0.08, 0.09, 0.34, 0.36, 0.08, 0.07]

    res = apply_bidirectional_temporal_polarity_lock(
        probs_seq,
        masks_seq,
        ent_seq,
        anchor_entropy_max=0.16,
        uncertain_entropy_min=0.18,
    )
    assert res["anchor_count"] == 4
    assert res["corrected_indices"] == [2, 3]
    for t in (2, 3):
        h_vec = res["headings"][t]
        assert h_vec is not None and h_vec[0] > 0.75
        p_t = res["part_probs_seq"][t]
        # Strict containment (0 px leakage) + valid probability simplex inside mask.
        assert float(np.sum(p_t[1:, ~mask])) == 0.0
        assert np.allclose(np.sum(p_t[1:, mask], axis=0), 1.0, atol=1e-5)


def test_photometry_codec_artifact_preserves_shape_and_dtype() -> None:
    img = np.full((96, 128, 3), 140, dtype=np.uint8)
    cv2.circle(img, (64, 48), 18, (40, 42, 46), -1)
    profile = VideoEnvironmentProfile(
        is_grayscale=True,
        lab_mean=[135.0, 128.0, 128.0],
        lab_std=[28.0, 4.0, 4.0],
        estimated_noise_sigma=2.5,
    )
    out = apply_environment_photometry(
        img,
        profile,
        strength=0.8,
        domain_randomization=0.2,
        codec_artifact_prob=1.0,
        rng=np.random.default_rng(7),
    )
    assert out.shape == img.shape
    assert out.dtype == np.uint8


def test_extract_silhouette_features_handles_edge_shapes_dtypes_and_nans() -> None:
    empty = np.zeros((0, 0), dtype=bool)
    f_empty = extract_unlabeled_silhouette_features(empty)
    assert f_empty["area_ratio"] == 0.0
    assert f_empty["subject_count"] == 1

    # Single-pixel mask with empty/tiny other_masks -> subject_count counts only valid others
    tiny = np.zeros((32, 32), dtype=bool)
    tiny[10, 10] = True
    f_tiny = extract_unlabeled_silhouette_features(
        tiny, other_masks=[np.zeros((32, 32), dtype=bool)]
    )
    assert f_tiny["subject_count"] == 1

    # Singleton 3D masks (H, W, 1) and (1, H, W) + float64 / (H, W, 1) / NaN images
    m = np.zeros((64, 64), dtype=bool)
    cv2.circle(m.view(np.uint8), (32, 32), 14, 1, -1)
    img_f64 = np.full((64, 64, 3), 180.0, dtype=np.float64)
    img_f64[32, 32, :] = float("nan")
    img_f64[0, 0, :] = float("inf")
    f_hw1 = extract_unlabeled_silhouette_features(
        m[:, :, None], img_f64, other_masks=[m[None, :, :]]
    )
    assert all(math.isfinite(float(v)) for v in f_hw1.values())
    assert f_hw1["subject_count"] == 2

    gray_hw1 = np.full((64, 64, 1), 90.0, dtype=np.float32)
    f_gray = extract_unlabeled_silhouette_features(m[None, :, :], gray_hw1)
    assert f_gray["fg_luminance"] == pytest.approx(90.0, abs=1e-4)

    with pytest.raises(ValueError):
        extract_unlabeled_silhouette_features(np.zeros((32,), dtype=bool))
    with pytest.raises(ValueError):
        extract_unlabeled_silhouette_features(np.zeros((32, 32, 3), dtype=bool))


def test_diagnose_and_adts_plan_resist_nans_infs_and_enforce_min_frames() -> None:
    # Empty observations -> uniform prior
    empty_diag = diagnose_unlabeled_failure_regimes([])
    assert empty_diag.total_instances == 0
    assert math.isclose(sum(empty_diag.regime_weights.values()), 1.0, rel_tol=1e-6)

    # Non-finite observation fields and thresholds must never crash or produce NaNs
    noisy_obs = [
        UnlabeledInstanceObservation(
            entropy=float("nan"),
            compactness=float("nan"),
            aspect_ratio=float("inf"),
            min_partner_distance_norm=float("nan"),
            fg_luminance=float("nan"),
            fg_bg_contrast=float("nan"),
            border_proximity=float("nan"),
        ),
        UnlabeledInstanceObservation(entropy=0.0, compactness=0.5, aspect_ratio=1.8),
    ]
    noisy_diag = diagnose_unlabeled_failure_regimes(
        noisy_obs,
        entropy_threshold=float("nan"),
        adaptive_top_fraction=float("nan"),
    )
    assert all(math.isfinite(v) for v in noisy_diag.regime_weights.values())
    assert noisy_diag.curled_failure_rate == 0.0

    # Inf weight & NaN diversity_floor must preserve exact iso-budget AND min_frames_per_scenario
    inf_diag = ActiveTwinDiagnosis(
        total_instances=20,
        flagged_instances=10,
        mean_entropy=0.25,
        p80_entropy=0.35,
        regime_weights={
            "curled_groom": float("inf"),
            "face_wash_groom": float("nan"),
            "social_huddle": 0.0,
            "bright_bedding_groom": 0.8,
            "wall_rear_explore": 0.0,
            "sharp_turn_pivot": 0.2,
            "arena_explore": 0.0,
        },
    )
    base_cfg = SimDatasetConfig(seed=42)
    plan_240 = build_adts_dataset_plan(
        inf_diag,
        base_cfg,
        total_frames=240,
        diversity_floor=float("nan"),
        min_frames_per_scenario=12,
    )
    summary_240 = summarize_adts_plan(plan_240)
    assert summary_240["total_frames"] == 240
    assert all(n >= 12 for n in summary_240["frames_by_scenario"].values())

    # Tiny budgets and diversity_floor extremes (0.0 and 1.0)
    for budget in (1, 3, 5):
        for floor in (0.0, 1.0):
            p_small = build_adts_dataset_plan(
                inf_diag,
                base_cfg,
                total_frames=budget,
                diversity_floor=floor,
                min_frames_per_scenario=4,
            )
            assert summarize_adts_plan(p_small)["total_frames"] == budget

    # Invalid total_frames or explicit empty allowed_scenarios must raise ValueError
    with pytest.raises(ValueError):
        build_adts_dataset_plan(inf_diag, base_cfg, total_frames=0)
    with pytest.raises(ValueError):
        build_adts_dataset_plan(inf_diag, base_cfg, total_frames=-5)
    with pytest.raises(ValueError):
        build_adts_dataset_plan(
            inf_diag, base_cfg, total_frames=20, allowed_scenarios=[]
        )


def test_temporal_polarity_lock_edge_cases_nans_zero_fg_and_gaps() -> None:
    h, w = 64, 64
    mask = np.zeros((h, w), dtype=bool)
    cv2.ellipse(mask.view(np.uint8), (32, 32), (18, 12), 0, 0, 360, 1, -1)

    def _make_probs(facing_right: bool) -> np.ndarray:
        probs = np.zeros((6, h, w), dtype=np.float32)
        probs[0, ~mask] = 1.0
        ys, xs = np.nonzero(mask)
        ant = xs >= 38 if facing_right else xs <= 26
        post = xs <= 22 if facing_right else xs >= 42
        torso = (~ant) & (~post)
        probs[1, ys[ant], xs[ant]] = 1.0
        probs[4, ys[torso], xs[torso]] = 1.0
        probs[5, ys[post], xs[post]] = 1.0
        return probs

    # Validation errors on empty or mismatched lengths
    with pytest.raises(ValueError):
        apply_bidirectional_temporal_polarity_lock([], [], [])
    with pytest.raises(ValueError):
        apply_bidirectional_temporal_polarity_lock([_make_probs(True)], [], [0.1])

    # Zero-anchor path leaves frames untouched
    res_no_anchor = apply_bidirectional_temporal_polarity_lock(
        [_make_probs(False), _make_probs(False)],
        [mask, mask],
        [0.40, 0.45],
        anchor_entropy_max=0.16,
    )
    assert res_no_anchor["anchor_count"] == 0
    assert res_no_anchor["corrected_indices"] == []

    # Background NaN in anchor, NaN entropy frame, zero-fg pixel inside mask, singleton 3D mask
    p_anchor_bg_nan = _make_probs(True)
    p_anchor_bg_nan[1, 0, 0] = float("nan")
    p_anchor_bg_nan[5, 0, 1] = float("inf")

    p_flip_with_zero_fg = _make_probs(False)
    p_flip_with_zero_fg[:, 32, 32] = 0.0  # zero-fg pixel inside mask

    p_nan_ent = _make_probs(False)

    res = apply_bidirectional_temporal_polarity_lock(
        [p_anchor_bg_nan, p_flip_with_zero_fg, p_nan_ent, _make_probs(True)],
        [mask[:, :, None], mask[None, :, :], mask, mask],
        [0.05, 0.35, float("nan"), 0.05],
        max_temporal_gap=4,
    )
    assert res["anchor_count"] == 2
    # Frame 1 fixed cleanly despite background NaN in frame 0; frame 2 (NaN entropy) skipped!
    assert res["corrected_indices"] == [1]
    fixed_p1 = res["part_probs_seq"][1]
    assert np.all(np.isfinite(fixed_p1))
    assert float(np.sum(fixed_p1[1:, ~mask])) == 0.0
    assert np.allclose(np.sum(fixed_p1[1:, mask], axis=0), 1.0, atol=1e-5)

    # max_temporal_gap boundary: anchor further than gap does not trigger fix
    res_far = apply_bidirectional_temporal_polarity_lock(
        [_make_probs(True), _make_probs(False), _make_probs(False), _make_probs(False)],
        [mask] * 4,
        [0.05, 0.17, 0.17, 0.35],
        max_temporal_gap=2,
    )
    assert res_far["corrected_indices"] == []


def test_photometry_codec_and_nan_profile_and_generator_codec_forwarding(
    tmp_path,
) -> None:
    rng_img = np.random.default_rng(11)
    img = rng_img.integers(20, 235, size=(64, 64, 3), dtype=np.uint8)
    nan_profile = VideoEnvironmentProfile(
        lab_mean=[float("nan"), 128.0, 128.0],
        lab_std=[float("nan"), 4.0, 4.0],
    )
    # Non-finite lab_mean/lab_std must NOT collapse the image to black
    out_nan = apply_environment_photometry(
        img,
        nan_profile,
        strength=0.9,
        domain_randomization=0.0,
        codec_artifact_prob=0.0,
        rng=np.random.default_rng(1),
    )
    assert np.mean(out_nan) > 40.0

    # Zero strength + zero DR must STILL apply codec artifacts when codec_artifact_prob=1.0
    out_codec = apply_environment_photometry(
        img,
        nan_profile,
        strength=0.0,
        domain_randomization=0.0,
        codec_artifact_prob=1.0,
        rng=np.random.default_rng(2),
    )
    assert out_codec.shape == img.shape
    assert not np.array_equal(out_codec, img)

    # match_foreground_and_composite honors codec_artifact_prob=1.0 even with profile=None
    fg_mask = np.zeros((64, 64), dtype=bool)
    cv2.circle(fg_mask.view(np.uint8), (32, 32), 16, 1, -1)
    bg = np.full((64, 64, 3), 180, dtype=np.uint8)
    comp_no_codec = match_foreground_and_composite(
        img,
        fg_mask,
        bg,
        None,
        match_photometry=False,
        domain_randomization=0.0,
        codec_artifact_prob=0.0,
        rng=np.random.default_rng(3),
    )
    comp_codec = match_foreground_and_composite(
        img,
        fg_mask,
        bg,
        None,
        match_photometry=False,
        domain_randomization=0.0,
        codec_artifact_prob=1.0,
        rng=np.random.default_rng(3),
    )
    assert not np.array_equal(comp_no_codec, comp_codec)


def test_sim2real_lean_install_imports_no_heavy_extras() -> None:
    forbidden = {
        "torch",
        "torchvision",
        "ultralytics",
        "matplotlib",
        "scipy",
        "sklearn",
        "skimage",
        "pandas",
        "playwright",
    }
    code = (
        "import sys, annolid.sim2real; "
        f"leaked = sorted(set({sorted(forbidden)!r}) & set(sys.modules)); "
        "assert not leaked, f'Heavy extras leaked: {leaked}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
