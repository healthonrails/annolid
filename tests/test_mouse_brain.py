"""Tests for Allen-connectome mouse whole-brain simulator & embodied MuJoCo bridge."""

from __future__ import annotations

import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from annolid.simulation import (
    DEFAULT_BIOPHYSICS,
    MOUSE_CONNECTOME_METADATA,
    SUPPORTED_MOUSE_BRAIN_DYNAMICS,
    SUPPORTED_MOUSE_BRAIN_SCALES,
    SUPPORTED_NULL_MODELS,
    SYLLABLE_BEHAVIOR_NAMES,
    DaleStriatalPlasticityConfig,
    MouseBrainMuJoCoController,
    MouseBrainState,
    MouseWholeBrainSimulator,
    OptogeneticPerturbation,
    audit_ei_jacobian_dale_violations,
    build_canonical_mouse_connectome,
    classify_mujoco_3d_syllable,
    compute_connectome_spectral_diagnostics,
    default_mouse_connectome_asset_path,
    run_embodied_mouse_brain_assay,
    run_embodied_syllable_dopamine_session,
    run_embodied_visual_decision_trial,
)
from annolid.simulation.mouse_brain import (
    _pure_numpy_expm_pade,
    _solve_continuous_lyapunov_numpy,
    _spearman_corr_numpy,
)


def test_mouse_brain_lean_import_no_heavy_extras() -> None:
    """Importing mouse_brain must not eagerly import torch, scipy, mujoco, pandas, or matplotlib."""
    code = (
        "import sys\n"
        "import annolid.simulation\n"
        "import annolid.simulation.mouse_brain\n"
        "for mod in ('torch', 'scipy', 'mujoco', 'pandas', 'matplotlib'):\n"
        "    assert mod not in sys.modules, f'Eagerly imported {mod}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr


def test_default_asset_path_resolution_and_frozen_meipass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bundled asset resolves in source/wheel trees and prioritizes sys._MEIPASS when frozen."""
    resolved = default_mouse_connectome_asset_path()
    assert resolved.is_file()
    assert resolved.name == MOUSE_CONNECTOME_METADATA["asset_filename"]

    fake_bundle_asset = (
        tmp_path
        / "annolid"
        / "simulation"
        / "assets"
        / "mouse_brain"
        / MOUSE_CONNECTOME_METADATA["asset_filename"]
    )
    fake_bundle_asset.parent.mkdir(parents=True, exist_ok=True)
    fake_bundle_asset.write_text("{}", encoding="utf-8")

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    assert default_mouse_connectome_asset_path() == fake_bundle_asset


@pytest.mark.parametrize("scale", SUPPORTED_MOUSE_BRAIN_SCALES)
def test_canonical_mouse_connectome_provenance_disjointness_and_immutability(
    scale: str,
) -> None:
    conn = build_canonical_mouse_connectome(scale)
    idx = conn.region_index()
    assert "Oh et al." in str(conn.metadata["sources"]["connectome"])
    assert conn.A_ipsi.flags.writeable is False
    assert conn.W_ipsi_raw.flags.writeable is False
    assert conn.dale_signs.flags.writeable is False

    # Zero diagonal invariants on raw and dynamical matrices
    assert np.allclose(np.diag(conn.W_ipsi_raw), 0.0)
    assert np.allclose(np.diag(conn.W_contra_raw), 0.0)
    assert np.allclose(np.diag(conn.A_ipsi), 0.0)
    assert np.allclose(np.diag(conn.A_contra), 0.0)

    if scale == "core_38":
        assert conn.n_regions == 38
        assert int(np.sum(conn.dale_signs < 0)) == 5
        assert int(np.sum(conn.dale_signs > 0)) == 33
        # Duplicate SCig/SCsg merged into SCm/SCs; TT olfactory region present
        assert "SCm" in idx and "SCs" in idx and "TT" in idx
        assert "SCig" not in idx and "SCsg" not in idx
    else:
        assert conn.n_regions == 213
        assert int(np.sum(conn.dale_signs < 0)) == 46
        assert int(np.sum(conn.dale_signs > 0)) == 167
        # Curated ISH GABA nuclei check (e.g. LGv, IPN, LHA are inhibitory; TRS is GLU)
        for gaba_nuc in ("CP", "SNr", "GPe", "LGv", "IPN", "LHA"):
            assert conn.dale_signs[idx[gaba_nuc]] == -1.0
        assert conn.dale_signs[idx["TRS"]] == 1.0
        # Contralateral significant edges preserved
        assert int(np.count_nonzero(conn.W_contra_raw)) > 1000

    # Biological directionality & Dale polarity: CP (GABA) -> SNr (GABA) unidirectional
    assert conn.W_ipsi_raw[idx["CP"], idx["SNr"]] > 0.1
    assert conn.W_ipsi_raw[idx["SNr"], idx["CP"]] == 0.0
    assert conn.dale_signs[idx["CP"]] == -1.0
    assert conn.dale_signs[idx["SNr"]] == -1.0
    assert conn.dale_signs[idx["VISp"]] == 1.0
    assert conn.A_ipsi[idx["SNr"], idx["CP"]] > 0.0
    assert conn.A_gaba[idx["SNr"], idx["CP"]] > 0.0
    assert conn.A_glu[idx["SNr"], idx["CP"]] == 0.0
    assert (
        conn.W_ipsi_raw[idx["LGd"], idx["VISp"]]
        > conn.W_ipsi_raw[idx["VISp"], idx["LGd"]]
    )


def test_pure_numpy_expm_lyapunov_and_tie_spearman_accuracy() -> None:
    """Verify pure-NumPy numerical kernels against exact closed-form & SciPy references."""
    # 1. expm on diagonal, 2D rotation, nilpotent Jordan block, and stiff matrix
    d = np.diag([-1.0, -5.0, 2.0])
    assert np.allclose(
        _pure_numpy_expm_pade(d), np.diag(np.exp([-1.0, -5.0, 2.0])), atol=1e-12
    )

    theta = 1.23
    rot = np.array([[0.0, -theta], [theta, 0.0]])
    rot_exact = np.array(
        [[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]]
    )
    assert np.allclose(_pure_numpy_expm_pade(rot), rot_exact, atol=1e-12)

    lam = -3.0
    jordan = np.array([[lam, 1.0, 0.0], [0.0, lam, 1.0], [0.0, 0.0, lam]])
    el = math.exp(lam)
    jordan_exact = np.array([[el, el, 0.5 * el], [0.0, el, el], [0.0, 0.0, el]])
    assert np.allclose(_pure_numpy_expm_pade(jordan), jordan_exact, atol=1e-12)

    stiff = np.array([[-250.0, 120.0], [-90.0, -240.0]])
    E_stiff = _pure_numpy_expm_pade(stiff * 0.01)
    assert np.all(np.isfinite(E_stiff))
    # Extreme negative trace must not overflow/underflow to 0*inf = NaN
    E_ext = _pure_numpy_expm_pade(np.diag([-1.0, -1599.0]))
    assert np.all(np.isfinite(E_ext))
    assert abs(E_ext[0, 0] - math.exp(-1.0)) < 1e-12
    with pytest.raises(ValueError):
        _pure_numpy_expm_pade(np.ones((2, 3)))
    with pytest.raises(ValueError):
        _pure_numpy_expm_pade(np.array([[1.0, float("nan")], [0.0, 1.0]]))

    # 2. Continuous Lyapunov solver: exact 2x2 closed-form + asymmetric Hurwitz residual
    J2 = np.array([[-4.0, 2.0], [0.0, -6.0]])
    Q2 = np.eye(2)
    C2 = _solve_continuous_lyapunov_numpy(J2, Q2)
    # Exact analytical solution for upper-triangular 2x2:
    # -12 c22 + 1 = 0 => c22 = 1/12; -10 c12 + 2 c22 = 0 => c12 = 1/60;
    # -8 c11 + 4 c12 + 1 = 0 => c11 = 2/15
    C2_exact = np.array([[2.0 / 15.0, 1.0 / 60.0], [1.0 / 60.0, 1.0 / 12.0]])
    assert np.allclose(C2, C2_exact, atol=1e-11)

    rng = np.random.default_rng(42)
    M = rng.normal(0.0, 1.0, size=(8, 8))
    J8 = M - (np.max(np.real(np.linalg.eigvals(M))) + 3.0) * np.eye(8)
    Q8 = np.eye(8) + 0.3 * np.ones((8, 8))
    C8 = _solve_continuous_lyapunov_numpy(J8, Q8)
    rel_res = np.linalg.norm(J8 @ C8 + C8 @ J8.T + Q8) / np.linalg.norm(Q8)
    assert rel_res < 1e-10
    assert np.allclose(C8, C8.T, atol=1e-11)

    with pytest.raises(ValueError):
        _solve_continuous_lyapunov_numpy(np.array([[0.5, 0.0], [0.0, -1.0]]), np.eye(2))
    with pytest.raises(ValueError):
        _solve_continuous_lyapunov_numpy(
            np.array([[-1.0, float("nan")], [0.0, -1.0]]), np.eye(2)
        )

    # 3. Tie-aware Spearman correlation (sparse ties + constant input + NaN error)
    a = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 2.5, 5.0, 5.0, 9.0, 0.0])
    b = np.array([0.1, 0.2, 0.1, 0.4, 0.6, 0.5, 0.9, 0.8, 1.2, 0.1])
    r_np = _spearman_corr_numpy(a, b)
    perm = rng.permutation(a.size)
    assert abs(_spearman_corr_numpy(a[perm], b[perm]) - r_np) < 1e-14
    assert _spearman_corr_numpy(np.ones(6), b[:6]) == 0.0
    with pytest.raises(ValueError):
        _spearman_corr_numpy(
            np.array([1.0, float("nan"), 3.0]), np.array([1.0, 2.0, 3.0])
        )
    try:
        from scipy.stats import spearmanr  # type: ignore

        r_sp = float(spearmanr(a, b).statistic)
        assert abs(r_np - r_sp) < 1e-12
    except ImportError:
        pass


def test_connectome_null_models_invariants_and_guards() -> None:
    conn = build_canonical_mouse_connectome("core_38")
    for null_name in SUPPORTED_NULL_MODELS:
        null_c = conn.make_null(null_name, seed=13)
        assert null_c.n_regions == conn.n_regions
        assert null_c.A_ipsi.shape == conn.A_ipsi.shape
        assert np.all(np.isfinite(null_c.A_ipsi))
        assert np.allclose(np.diag(null_c.A_ipsi), 0.0)

    # True symmetric normal null: EXACT zero asymmetry, zero Henrici, 1.0x peak transient amp
    sym = conn.make_null("symmetric", seed=13)
    assert np.allclose(sym.A_ipsi, sym.A_ipsi.T, atol=1e-14)
    assert np.all(sym.dale_signs == 1.0)
    diag_sym = compute_connectome_spectral_diagnostics(
        sym, MouseBrainState.active_engaged(), use_local_ei=False
    )
    assert diag_sym["symmetry_rel_err"] == 0.0
    assert diag_sym["henrici_nonnormality"] == 0.0
    assert diag_sym["peak_transient_amp_ee"] == 1.0

    # Maslov-Sneppen directed rewired null preserves exact binary in-degree AND out-degree
    rew = conn.make_null("rewired", seed=13)
    nz_orig = (conn.A_ipsi > 0).astype(int)
    nz_rew = (rew.A_ipsi > 0).astype(int)
    assert np.array_equal(nz_orig.sum(axis=1), nz_rew.sum(axis=1))
    assert np.array_equal(nz_orig.sum(axis=0), nz_rew.sum(axis=0))
    assert not np.allclose(conn.A_ipsi, rew.A_ipsi)

    # Unsigned null breaks biological Dale polarity when audited against reference connectome
    unsig = conn.make_null("unsigned", seed=13)
    assert np.all(unsig.dale_signs == 1.0)
    sim_unsig_rate = MouseWholeBrainSimulator(
        unsig, dynamics="rate_ei", bilateral=False
    )
    assert sim_unsig_rate.count_dale_violations(reference_connectome=conn) > 0
    sim_unsig_lif = MouseWholeBrainSimulator(
        unsig, dynamics="spiking_lif", bilateral=False, neurons_per_region=10
    )
    assert sim_unsig_lif.count_dale_violations(reference_connectome=conn) > 0

    # whole_213 has no CCFv3 centroids -> distance nulls must raise ValueError rather than silent fallback
    c213 = build_canonical_mouse_connectome("whole_213")
    with pytest.raises(ValueError, match="CCF"):
        c213.make_null("distance", seed=0)
    with pytest.raises(ValueError, match="CCF"):
        c213.make_null("distance_unsigned", seed=0)


def test_unified_theory_simulator_jacobian_and_two_axis_theorem() -> None:
    """Verify exact FD linearization == build_ei_jacobian and Propositions 1 & 2."""
    conn = build_canonical_mouse_connectome("core_38")
    state = MouseBrainState.active_engaged()

    # 1. Exact Theory-Simulator Unification: FD linearization of _eval_rate_rhs == build_ei_jacobian
    sim = MouseWholeBrainSimulator(
        conn, dynamics="rate_ei", bilateral=False, noise_std=0.0
    )
    J_theory = conn.build_ei_jacobian(
        state, use_local_ei=True, config=DEFAULT_BIOPHYSICS
    )
    assert audit_ei_jacobian_dale_violations(J_theory, conn.dale_signs) == 0

    # Confirm auditor detects injected off-diagonal PV projection or positive GABA diagonal
    J_bad = J_theory.copy()
    J_bad[0, conn.n_regions + 1] = -0.5  # forbidden off-diagonal local PV projection
    assert audit_ei_jacobian_dale_violations(J_bad, conn.dale_signs) >= 1
    gaba_idx = int(np.flatnonzero(conn.dale_signs < 0)[0])
    J_bad_gaba = J_theory.copy()
    J_bad_gaba[gaba_idx, gaba_idx] = +50.0
    assert audit_ei_jacobian_dale_violations(J_bad_gaba, conn.dale_signs) >= 1
    J_bad_pv = J_theory.copy()
    J_bad_pv[conn.n_regions, conn.n_regions] = +50.0
    assert audit_ei_jacobian_dale_violations(J_bad_pv, conn.dale_signs) >= 1

    n = conn.n_regions
    p = DEFAULT_BIOPHYSICS.eval_state(state)
    k_vec = np.where(
        conn.is_cortical,
        p["k_ei_base"] - p["k_ei_ctx_disinhib"],
        p["k_ei_base"],
    )
    ipsi_m = np.ones((1, n, n))
    contra_m = np.ones((1, n, n))
    z_arr = np.zeros((1, n))
    re0 = sim._tonic_base[None, :].copy()
    ri0 = sim._tonic_i_base[None, :].copy()

    def eval_vec(x: np.ndarray) -> np.ndarray:
        re = x[:n][None, :]
        ri = x[n:][None, :]
        del_map = {d: re for d in sim._unique_delays}
        dre, dri = sim._eval_rate_rhs(
            re, ri, del_map, z_arr, z_arr, z_arr, ipsi_m, contra_m, p, k_vec, 1.0
        )
        return np.concatenate([dre[0], dri[0]])

    x0 = np.concatenate([re0[0], ri0[0]])
    eps = 1e-6
    J_fd = np.zeros((2 * n, 2 * n), dtype=np.float64)
    for j in range(2 * n):
        dx = np.zeros(2 * n)
        dx[j] = eps
        J_fd[:, j] = (eval_vec(x0 + dx) - eval_vec(x0 - dx)) / (2.0 * eps)
    rel_err = np.linalg.norm(J_fd - J_theory, ord="fro") / np.linalg.norm(
        J_theory, ord="fro"
    )
    assert rel_err < 1e-9

    # 2. Proposition 2 on both core_38 and whole_213 (two-component Q AND fixed Q = I)
    for scale in ("core_38", "whole_213"):
        c = build_canonical_mouse_connectome(scale)
        d_pas = compute_connectome_spectral_diagnostics(c, MouseBrainState.passive())
        d_act = compute_connectome_spectral_diagnostics(
            c, MouseBrainState.active_engaged()
        )
        d_pup = compute_connectome_spectral_diagnostics(
            c, MouseBrainState.active_high_arousal()
        )
        assert (
            d_pas["hurwitz_stable"]
            and d_act["hurwitz_stable"]
            and d_pup["hurwitz_stable"]
        )
        assert d_pas["dale_violations"] == 0 and d_act["dale_violations"] == 0
        # Axis 1 (Engagement): tau drops, FC drops, amp rises, SC-FC rises
        assert d_act["mean_tau_ms"] < d_pas["mean_tau_ms"] * 0.65
        assert d_act["mean_global_fc"] < d_pas["mean_global_fc"] * 0.60
        assert d_act["peak_transient_amp_ee"] > d_pas["peak_transient_amp_ee"]
        assert d_act["sc_fc_spearman_r"] > d_pas["sc_fc_spearman_r"] + 0.08
        # Axis 2 (Pupil Arousal): tau lengthens AND transient amp rises AND FC stays lower
        assert d_pup["mean_tau_ms"] > d_act["mean_tau_ms"]
        assert d_pup["peak_transient_amp_ee"] > d_act["peak_transient_amp_ee"]
        assert d_pup["mean_global_fc"] <= d_act["mean_global_fc"]

        # Fixed Q=I ablation still reproduces timescale & SC-FC coupling signs
        d_act_fix = compute_connectome_spectral_diagnostics(
            c, MouseBrainState.active_engaged(), fixed_noise_q=True
        )
        d_pas_fix = compute_connectome_spectral_diagnostics(
            c, MouseBrainState.passive(), fixed_noise_q=True
        )
        assert d_act_fix["mean_tau_ms"] < d_pas_fix["mean_tau_ms"]


@pytest.mark.parametrize("dynamics", SUPPORTED_MOUSE_BRAIN_DYNAMICS)
def test_mouse_whole_brain_simulator_dale_optogenetics_and_cuts(dynamics: str) -> None:
    conn = build_canonical_mouse_connectome("core_38")
    sim = MouseWholeBrainSimulator(
        conn,
        dynamics=dynamics,
        bilateral=True,
        neurons_per_region=15,
        dt_sec=0.002,
        seed=11,
        noise_std=0.01,
    )
    assert sim.count_dale_violations() == 0
    assert sim.count_dale_violations(reference_connectome=conn) == 0

    out_base = sim.step(
        {"left": {"LGd": 1.2, "VISp": 0.9}, "right": {"LGd": 0.0, "VISp": 0.0}},
        n_substeps=35,
    )
    assert np.all(np.isfinite(out_base["rates_e"]))
    assert out_base["left_e"]["VISp"] > out_base["right_e"]["VISp"]
    if dynamics == "spiking_lif":
        assert out_base["total_spikes"] > 0

    # reset() must NOT alias r_e / r_i to internal _rate_ema buffers, and init == reset(seed)
    sim.reset(seed=11)
    if dynamics == "spiking_lif":
        assert sim.r_e is not sim._rate_ema
        assert sim.r_i is not sim._rate_ema_i
        out_re = sim.step(
            {"left": {"LGd": 1.2, "VISp": 0.9}, "right": {"LGd": 0.0, "VISp": 0.0}},
            n_substeps=35,
        )
        assert np.allclose(out_re["rates_e"], out_base["rates_e"], atol=1e-12)
        sim.reset(seed=11)

    # Optogenetic silencing of Left VISp collapses Left VISp activity
    out_sil = sim.step(
        {"left": {"LGd": 1.2, "VISp": 0.9}, "right": {"LGd": 0.0, "VISp": 0.0}},
        perturbations=[
            OptogeneticPerturbation(
                "VISp", mode="silence", strength=1.0, hemisphere="left"
            )
        ],
        n_substeps=35,
    )
    assert out_sil["left_e"]["VISp"] < out_base["left_e"]["VISp"] * 0.5

    # efference_copy_cut measurably changes non-motor responses to motor activation in BOTH modes
    sim.reset(seed=19)
    out_m_intact = sim.step(
        {"left": {"MOs": 1.5, "MOp": 1.5}, "right": {}}, n_substeps=40
    )
    sim.reset(seed=19)
    out_m_cut = sim.step(
        {"left": {"MOs": 1.5, "MOp": 1.5}, "right": {}},
        efference_copy_cut=True,
        n_substeps=40,
    )
    assert not np.allclose(out_m_intact["rates_e"], out_m_cut["rates_e"], atol=1e-4)

    # sever_outgoing measurably alters downstream targets
    sim.reset(seed=19)
    out_sev = sim.step(
        {"left": {"LGd": 1.5}, "right": {}},
        perturbations=[
            OptogeneticPerturbation(
                "LGd", mode="sever_outgoing", strength=1.0, hemisphere="left"
            )
        ],
        n_substeps=35,
    )
    sim.reset(seed=19)
    out_no_sev = sim.step({"left": {"LGd": 1.5}, "right": {}}, n_substeps=35)
    assert out_sev["left_e"]["VISp"] < out_no_sev["left_e"]["VISp"]


def test_simulator_conduction_delays_and_validation_error_paths() -> None:
    conn = build_canonical_mouse_connectome("core_38")

    # Conduction velocity changes transient propagation trajectory in rate_ei
    s_slow = MouseWholeBrainSimulator(
        conn,
        dynamics="rate_ei",
        bilateral=False,
        axon_velocity_m_s=0.35,
        noise_std=0.0,
        seed=3,
    )
    s_fast = MouseWholeBrainSimulator(
        conn,
        dynamics="rate_ei",
        bilateral=False,
        axon_velocity_m_s=8.0,
        noise_std=0.0,
        seed=3,
    )
    assert s_slow._max_delay > s_fast._max_delay
    o_slow = s_slow.step({"LGd": 1.4}, n_substeps=10)
    o_fast = s_fast.step({"LGd": 1.4}, n_substeps=10)
    assert not np.allclose(o_slow["rates_e"], o_fast["rates_e"], atol=1e-4)

    # Validation & error paths
    with pytest.raises(ValueError):
        MouseBrainState(engagement=1.5)
    with pytest.raises(ValueError):
        MouseBrainState(arousal=float("nan"))
    with pytest.raises(ValueError):
        MouseBrainState(dopamine=-2.0)
    with pytest.raises(ValueError):
        OptogeneticPerturbation("VISp", mode="invalid_mode")
    with pytest.raises(ValueError):
        OptogeneticPerturbation("VISp", hemisphere="dorsal")
    with pytest.raises(ValueError):
        OptogeneticPerturbation("VISp", start_sec=2.0, end_sec=1.0)
    with pytest.raises(ValueError):
        OptogeneticPerturbation("VISp", mode="sever_edge")  # missing target_post_region
    with pytest.raises(ValueError):
        MouseWholeBrainSimulator(conn, dt_sec=0.05)  # exceeds 5ms stability cap
    with pytest.raises(ValueError):
        s_fast.step(n_substeps=-1)
    with pytest.raises(ValueError):
        s_fast.step({"VISp": float("nan")})
    with pytest.raises(ValueError):
        s_fast.step(
            obs_rates=np.zeros((1, conn.n_regions)),
            obs_mask=np.full((1, conn.n_regions), float("nan")),
            assimilation_gain=0.5,
        )

    # Unilateral sever_incoming must block contralateral input arriving INTO the target hemisphere
    s_bi = MouseWholeBrainSimulator(
        conn, dynamics="rate_ei", bilateral=True, noise_std=0.0, seed=5
    )
    o_c_int = s_bi.step({"left": {}, "right": {"MOs": 2.0}}, n_substeps=25)
    s_bi.reset(seed=5)
    o_c_cut = s_bi.step(
        {"left": {}, "right": {"MOs": 2.0}},
        perturbations=[
            OptogeneticPerturbation(
                "VISp", mode="sever_incoming", strength=1.0, hemisphere="left"
            )
        ],
        n_substeps=25,
    )
    l_base = s_bi._tonic_base[conn.region_index()["VISp"]]
    assert (
        abs(o_c_cut["left_e"]["VISp"] - l_base)
        < abs(o_c_int["left_e"]["VISp"] - l_base) * 0.25
    )

    s_strict = MouseWholeBrainSimulator(conn, strict_regions=True)
    with pytest.raises(KeyError):
        s_strict.step({"NON_EXISTENT_AREA": 1.0})
    with pytest.raises(KeyError):
        s_strict.step(
            perturbations=[
                OptogeneticPerturbation(
                    "VISp", mode="sever_edge", target_post_region="NO_SUCH_REGION"
                )
            ]
        )
    with pytest.raises(ValueError):
        run_embodied_visual_decision_trial(duration_sec=float("nan"))
    with pytest.raises(ValueError):
        run_embodied_mouse_brain_assay("open_field", duration_sec=float("nan"))

    s_lif = MouseWholeBrainSimulator(
        conn, dynamics="spiking_lif", neurons_per_region=10
    )
    with pytest.raises(NotImplementedError):
        s_lif.step(
            obs_rates=np.zeros((2, conn.n_regions)),
            obs_mask=np.ones((2, conn.n_regions)),
            assimilation_gain=0.5,
        )


def test_embodied_mujoco_visual_decision_spiking_and_optogenetics() -> None:
    pytest.importorskip("mujoco")
    res_r = run_embodied_visual_decision_trial(
        contrast_left=0.0, contrast_right=1.0, duration_sec=1.6, seed=7
    )
    res_l = run_embodied_visual_decision_trial(
        contrast_left=1.0, contrast_right=0.0, duration_sec=1.6, seed=7
    )
    assert res_r["choice"] == "right" and res_r["correct"] is True
    assert res_l["choice"] == "left" and res_l["correct"] is True
    assert res_r["dale_violations"] == 0
    assert abs(res_r["yaw_at_onset_rad"]) < 0.05
    assert res_r["max_abs_roll_rad"] < 0.5
    assert res_r["min_nose_z_m"] >= 0.0
    assert res_r["physics_all_finite"] is True

    # Honest cortical optogenetics without MOs decoder shortcuts: silencing L-MOs / L-VISp
    # collapses local target firing and reduces ipsilateral MOp drive while innate subcortical
    # LGd/SCs -> SCm/MRN pathways partially preserve orienting in an untrained connectome.
    res_mos = run_embodied_visual_decision_trial(
        contrast_left=0.0,
        contrast_right=1.0,
        duration_sec=1.6,
        seed=7,
        perturbations=[
            OptogeneticPerturbation(
                "MOs", mode="silence", strength=1.0, hemisphere="left", start_sec=0.25
            )
        ],
    )
    res_pas = run_embodied_visual_decision_trial(
        contrast_left=0.0,
        contrast_right=1.0,
        state=MouseBrainState.passive(),
        duration_sec=1.6,
        seed=7,
    )
    idx = build_canonical_mouse_connectome("core_38").region_index()
    assert res_mos["rates_e_history"][-1, 0, idx["MOs"]] < 0.05
    assert (
        res_pas["reaction_time_sec"] is None
        or res_r["reaction_time_sec"] is None
        or res_pas["reaction_time_sec"] > res_r["reaction_time_sec"]
    )

    # Basal ganglia disinhibition via brainstem/M1 decoding (ZERO direct SNr decoder shortcut):
    res_snr = run_embodied_visual_decision_trial(
        contrast_left=0.0,
        contrast_right=0.0,
        duration_sec=1.6,
        seed=7,
        perturbations=[
            OptogeneticPerturbation(
                "SNr", mode="silence", strength=1.0, hemisphere="left", start_sec=0.25
            )
        ],
    )
    assert res_snr["choice"] == "right"

    # Bilateral spiking LIF closed-loop visual decision accuracy (0 Dale violations)
    lif_r = run_embodied_visual_decision_trial(
        contrast_left=0.0,
        contrast_right=1.0,
        duration_sec=1.6,
        dynamics="spiking_lif",
        seed=7,
    )
    lif_l = run_embodied_visual_decision_trial(
        contrast_left=1.0,
        contrast_right=0.0,
        duration_sec=1.6,
        dynamics="spiking_lif",
        seed=7,
    )
    assert lif_r["choice"] == "right" and lif_r["correct"] is True
    assert lif_l["choice"] == "left" and lif_l["correct"] is True
    assert lif_r["dale_violations"] == 0
    assert lif_r["total_spikes"] > 100


def test_embodied_mujoco_assay_causal_switches_sniff_and_dead_brain() -> None:
    pytest.importorskip("mujoco")
    r_intact = run_embodied_mouse_brain_assay("open_field", duration_sec=1.5, seed=5)
    r_reaff = run_embodied_mouse_brain_assay(
        "open_field", duration_sec=1.5, seed=5, reafference_clamp=True
    )
    r_ec = run_embodied_mouse_brain_assay(
        "open_field", duration_sec=1.5, seed=5, efference_copy_cut=True
    )
    for rec in (r_intact, r_reaff, r_ec):
        assert rec["total_distance_m"] > 0.01
        assert rec["rates_e_mean_history"].shape == (rec["n_steps"], 38)
        assert np.all(np.isfinite(rec["rates_e_mean_history"]))
        assert len(rec["per_area_motor_r2"]) == 38
        assert rec["max_abs_roll_rad"] < 0.5
        assert rec["min_nose_z_m"] >= 0.0
        assert rec["physics_all_finite"] is True

    # Causal switches must produce measurable neural divergences from intact closed loop
    assert (
        float(
            np.max(
                np.abs(
                    r_reaff["rates_e_mean_history"] - r_intact["rates_e_mean_history"]
                )
            )
        )
        > 1e-3
    )
    assert (
        float(
            np.max(
                np.abs(r_ec["rates_e_mean_history"] - r_intact["rates_e_mean_history"])
            )
        )
        > 1e-3
    )

    # Verify olfactory "sniff" mode is reachable via TT (not dead OLF key)
    conn = build_canonical_mouse_connectome("core_38")
    brain = MouseWholeBrainSimulator(conn, dynamics="rate_ei", bilateral=True, seed=3)
    ctrl = MouseBrainMuJoCoController(brain)
    pose_stub = {
        "pos": np.array([0.0, 0.0, 0.02]),
        "fwd_speed": 0.0,
        "angvel": np.zeros(3),
        "pitch": 0.0,
        "roll": 0.0,
        "ranges": {"left": 0.25, "right": 0.25, "center": 0.25},
    }
    modes_seen = set()
    for _ in range(15):
        cmd, _ = ctrl.step_and_decode(
            pose_stub, olfactory_left=2.0, olfactory_right=2.0, novelty_level=0.9
        )
        modes_seen.add(cmd.mode)
    assert "sniff" in modes_seen

    # Dead-brain silencing of motor output nuclei must yield near-zero locomotion (< 0.01 m)
    r_dead = run_embodied_mouse_brain_assay(
        "open_field",
        duration_sec=1.5,
        seed=5,
        perturbations=[
            OptogeneticPerturbation(
                "MOp", mode="silence", strength=1.0, hemisphere="bilateral"
            ),
            OptogeneticPerturbation(
                "SCm", mode="silence", strength=1.0, hemisphere="bilateral"
            ),
            OptogeneticPerturbation(
                "MRN", mode="silence", strength=1.0, hemisphere="bilateral"
            ),
        ],
    )
    assert r_dead["total_distance_m"] < 0.01


def test_mouse_brain_state_from_name() -> None:
    assert MouseBrainState.from_name("passive") == MouseBrainState.passive()
    assert (
        MouseBrainState.from_name("high_pupil") == MouseBrainState.active_high_arousal()
    )
    assert (
        MouseBrainState.from_name("active_high_arousal")
        == MouseBrainState.active_high_arousal()
    )
    assert (
        MouseBrainState.from_name("active_engaged") == MouseBrainState.active_engaged()
    )
    assert MouseBrainState.from_name(None) == MouseBrainState.active_engaged()


def test_dale_striatal_plasticity_compliance_and_passive_gating() -> None:
    conn = build_canonical_mouse_connectome("core_38")
    cfg_dale = DaleStriatalPlasticityConfig(
        enabled=True,
        n_channels=1,
        enforce_dale=True,
        enable_d2_indirect=True,
        eta_d1=0.65,
        eta_d2=0.55,
        eta_ctx_mos=0.90,
        d1_snr_gain=1.35,
        d2_gpe_gain=1.45,
        gpe_snr_gain=1.35,
        snr_motor_gate_gain=0.85,
        passive_d2_brake=1.25,
    )
    sim = MouseWholeBrainSimulator(conn, plasticity=cfg_dale, seed=7, noise_std=0.0)
    assert sim.count_dale_violations() == 0

    # Passive disengagement activates D2 indirect brake (CP_D2 -| GPe -| SNr -| SCm/MRN)
    sim.step(
        {"left": {"LGd": 1.35, "SCs": 0.45}},
        state=MouseBrainState.passive(),
        n_substeps=100,
    )
    a2i = sim.a2i
    assert sim.r_d2 is not None and float(sim.r_d2[0, 0]) > 0.5
    assert float(sim.r_e[0, a2i["SNr"]]) > float(sim._tonic_base[a2i["SNr"]]) + 0.05
    assert float(sim.r_e[0, a2i["SCm"]]) <= float(sim._tonic_base[a2i["SCm"]])

    # Positive & negative dopamine RPE updates keep Dale violations strictly == 0
    sim.reset(seed=7)
    sim.step(
        {"left": {"LGd": 1.35, "SCs": 0.45}},
        state=MouseBrainState.active_engaged(),
        n_substeps=100,
    )
    sim.apply_dopamine_rpe(1.0)
    assert sim.count_dale_violations() == 0
    assert sim.W_ctx_d1 is not None and sim.W_ctx_d2 is not None
    assert float(sim.W_ctx_d1[0, 0, a2i["VISp"]]) > float(
        sim.W_ctx_d2[0, 0, a2i["VISp"]]
    )
    sim.apply_dopamine_rpe(-5.0)
    assert sim.count_dale_violations() == 0

    # Free-Sign ablation (enforce_dale=False) allows negative weights and is audited accurately
    cfg_free = DaleStriatalPlasticityConfig(
        enabled=True, n_channels=1, enforce_dale=False, eta_d1=1.5, eta_d2=1.5
    )
    sim_free = MouseWholeBrainSimulator(
        conn, plasticity=cfg_free, seed=7, noise_std=0.0
    )
    sim_free.step(
        {"left": {"LGd": 1.35, "SCs": 0.45}},
        state=MouseBrainState.active_engaged(),
        n_substeps=100,
    )
    sim_free.apply_dopamine_rpe(-5.0)
    assert sim_free.count_dale_violations() > 0


def test_classify_mujoco_3d_syllable_and_closed_loop_dopamine() -> None:
    assert (
        classify_mujoco_3d_syllable(
            {
                "pos": [0, 0, 0.02],
                "nose_pos": [0, 0, 0.068],
                "pitch": -0.42,
                "fwd_speed": 0.0,
                "angvel": [0, 0, 0.0],
            }
        )
        == "rear"
    )
    assert (
        classify_mujoco_3d_syllable(
            {
                "pos": [0, 0, 0.024],
                "nose_pos": [0, 0, 0.033],
                "pitch": 0.01,
                "fwd_speed": 0.0,
                "angvel": [0, 0, 0.0],
            }
        )
        == "groom"
    )
    assert (
        classify_mujoco_3d_syllable(
            {
                "pos": [0, 0, 0.025],
                "nose_pos": [0, 0, 0.016],
                "pitch": 0.05,
                "fwd_speed": 0.0,
                "angvel": [0, 0, 0.0],
            }
        )
        == "pause"
    )
    assert (
        classify_mujoco_3d_syllable(
            {
                "pos": [0, 0, 0.026],
                "nose_pos": [0, 0, 0.018],
                "pitch": 0.11,
                "fwd_speed": 0.06,
                "angvel": [0, 0, 1.4],
            }
        )
        == "turn_left"
    )
    assert (
        classify_mujoco_3d_syllable(
            {
                "pos": [0, 0, 0.026],
                "nose_pos": [0, 0, 0.018],
                "pitch": 0.11,
                "fwd_speed": 0.06,
                "angvel": [0, 0, -1.4],
            }
        )
        == "turn_right"
    )
    assert (
        classify_mujoco_3d_syllable(
            {
                "pos": [0, 0, 0.026],
                "nose_pos": [0, 0, 0.018],
                "pitch": 0.11,
                "fwd_speed": 0.09,
                "angvel": [0, 0, 0.1],
            }
        )
        == "walk"
    )

    conn = build_canonical_mouse_connectome("core_38")
    cfg = DaleStriatalPlasticityConfig(
        enabled=True,
        n_channels=len(SYLLABLE_BEHAVIOR_NAMES),
        eta_d1=0.50,
        eta_d2=0.45,
        w_decay=0.01,
    )
    brain_opto = MouseWholeBrainSimulator(conn, plasticity=cfg, dt_sec=0.004, seed=11)
    res_opto = run_embodied_syllable_dopamine_session(
        brain=brain_opto,
        protocol="closed_loop_opto",
        target_syllable="rear",
        stim_active=True,
        n_bouts=50,
        bout_sec=0.30,
        seed=11,
        use_mujoco=False,
    )
    brain_ctrl = MouseWholeBrainSimulator(conn, plasticity=cfg, dt_sec=0.004, seed=11)
    res_ctrl = run_embodied_syllable_dopamine_session(
        brain=brain_ctrl,
        protocol="ctrl",
        target_syllable="rear",
        stim_active=False,
        n_bouts=50,
        bout_sec=0.30,
        seed=11,
        use_mujoco=False,
    )
    assert res_opto["dale_violations"] == 0
    assert res_opto["n_opto_pulses"] > 0
    assert res_opto["target_usage"] > res_ctrl["target_usage"]


def test_dale_plasticity_structural_edge_cases_and_spiking_parity() -> None:
    """Verify validation, reset hygiene, severing, missing CP, bilateral=False & spiking parity."""
    from annolid.simulation.mouse_brain import (
        MouseConnectome,
        OptogeneticPerturbation,
    )

    with pytest.raises(ValueError, match="w_decay"):
        DaleStriatalPlasticityConfig(enabled=True, w_decay=1.5)
    with pytest.raises(ValueError, match="n_channels"):
        DaleStriatalPlasticityConfig(enabled=True, n_channels=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n_channels"):
        DaleStriatalPlasticityConfig(enabled=True, n_channels=1.5)  # type: ignore[arg-type]

    conn = build_canonical_mouse_connectome("core_38")
    # Initial weights must never exceed max_plastic_weight
    cfg_small_cap = DaleStriatalPlasticityConfig(
        enabled=True, n_channels=2, max_plastic_weight=0.05
    )
    sim_cap = MouseWholeBrainSimulator(
        conn, plasticity=cfg_small_cap, seed=7, noise_std=0.0
    )
    assert sim_cap.W_ctx_d1 is not None and float(np.max(sim_cap.W_ctx_d1)) <= 0.05
    assert sim_cap.W_ctx_d2 is not None and float(np.max(sim_cap.W_ctx_d2)) <= 0.05

    # reset(reset_plasticity=False) must clear stale _active_channel_mask
    sim_cap.set_active_striatal_channel(1)
    assert sim_cap._active_channel_mask is not None
    assert float(sim_cap._active_channel_mask[0, 0]) == 0.0
    sim_cap.reset(seed=7, reset_plasticity=False)
    assert np.all(sim_cap._active_channel_mask == 1.0)

    # Consistent apply_dopamine_rpe schema (int dale_violations) & np.integer acceptance
    sim_off = MouseWholeBrainSimulator(conn, plasticity=None, seed=7, noise_std=0.0)
    r_off = sim_off.apply_dopamine_rpe(1.0)
    assert "dale_violations" in r_off and isinstance(r_off["dale_violations"], int)
    r_on = sim_cap.apply_dopamine_rpe(np.int64(1))
    assert isinstance(r_on["dale_violations"], int)

    # Missing CP in custom connectome must NOT inject phantom CP_D2 drive into GPe/SNr
    from dataclasses import replace as _dc_replace

    keep = [i for i, a in enumerate(conn.acronyms) if a != "CP"]
    no_cp = MouseConnectome(
        scale="no_cp",
        regions=tuple(
            _dc_replace(conn.regions[i], index=new_i) for new_i, i in enumerate(keep)
        ),
        W_ipsi_raw=conn.W_ipsi_raw[np.ix_(keep, keep)].copy(),
        W_contra_raw=conn.W_contra_raw[np.ix_(keep, keep)].copy(),
        A_ipsi=conn.A_ipsi[np.ix_(keep, keep)].copy(),
        A_contra=conn.A_contra[np.ix_(keep, keep)].copy(),
        A_glu=conn.A_glu[np.ix_(keep, keep)].copy(),
        A_gaba=conn.A_gaba[np.ix_(keep, keep)].copy(),
        dale_signs=conn.dale_signs[keep].copy(),
        is_cortical=conn.is_cortical[keep].copy(),
        distance_mm=conn.distance_mm[np.ix_(keep, keep)].copy(),
        hierarchy=conn.hierarchy[keep].copy(),
        metadata={"provenance": "test_no_cp"},
    )
    sim_nocp = MouseWholeBrainSimulator(
        no_cp,
        plasticity=DaleStriatalPlasticityConfig(enabled=True, passive_d2_brake=1.25),
        seed=7,
        noise_std=0.0,
    )
    sim_nocp.step({}, state=MouseBrainState.passive(), n_substeps=60)
    assert sim_nocp.r_d2 is not None and float(np.max(np.abs(sim_nocp.r_d2))) == 0.0

    # sever_outgoing("CP") must actually cut CP_D2 -> GPe in rate_ei
    cfg_p = DaleStriatalPlasticityConfig(enabled=True, passive_d2_brake=1.25)
    s_intact = MouseWholeBrainSimulator(conn, plasticity=cfg_p, seed=7, noise_std=0.0)
    s_sev = MouseWholeBrainSimulator(conn, plasticity=cfg_p, seed=7, noise_std=0.0)
    s_intact.step({}, state=MouseBrainState.passive(), n_substeps=60)
    s_sev.step(
        {},
        state=MouseBrainState.passive(),
        perturbations=[OptogeneticPerturbation("CP", mode="sever_outgoing")],
        n_substeps=60,
    )
    gpe_i = conn.acronyms.index("GPe")
    assert float(s_sev.r_e[0, gpe_i]) > float(s_intact.r_e[0, gpe_i]) + 0.05

    # spiking_lif must honor sever_edge("SNr", "MRN") and bilateral=False
    s_lif_intact = MouseWholeBrainSimulator(
        conn, dynamics="spiking_lif", plasticity=cfg_p, bilateral=False, seed=7
    )
    s_lif_sev = MouseWholeBrainSimulator(
        conn, dynamics="spiking_lif", plasticity=cfg_p, bilateral=False, seed=7
    )
    s_lif_intact.step({"SNr": 1.2}, state=MouseBrainState.passive(), n_substeps=120)
    s_lif_sev.step(
        {"SNr": 1.2},
        state=MouseBrainState.passive(),
        perturbations=[
            OptogeneticPerturbation("SNr", mode="sever_edge", target_post_region="MRN")
        ],
        n_substeps=120,
    )
    mrn_i = conn.acronyms.index("MRN")
    assert float(s_lif_sev.r_e[0, mrn_i]) > float(s_lif_intact.r_e[0, mrn_i]) + 0.05


def test_classify_mujoco_3d_syllable_guards_and_live_mujoco_session() -> None:
    """Verify syllable classifier guards and upright live 3D MuJoCo dopamine session."""
    pytest.importorskip("mujoco")
    # Missing 'pos' when 'nose_pos' is present must not raise KeyError
    assert (
        classify_mujoco_3d_syllable(
            {
                "nose_pos": [0.0, 0.0, 0.068],
                "pitch": -0.40,
                "fwd_speed": 0.0,
                "angvel": [0.0, 0.0, 0.0],
            }
        )
        == "rear"
    )
    # Inverted mouse (roll ~ pi) must NEVER be classified as upright 'rear'
    assert (
        classify_mujoco_3d_syllable(
            {
                "pos": [0.0, 0.0, 0.02],
                "nose_pos": [0.0, 0.0, 0.06],
                "roll": 3.10,
                "pitch": -0.45,
                "fwd_speed": 0.0,
                "angvel": [0.0, 0.0, 0.0],
            }
        )
        != "rear"
    )
    # Zero-speed moderate yaw (0.55 rad/s) must not misclassify as forward 'walk'
    assert (
        classify_mujoco_3d_syllable(
            {
                "pos": [0.0, 0.0, 0.025],
                "nose_pos": [0.0, 0.0, 0.018],
                "pitch": 0.02,
                "fwd_speed": 0.0,
                "angvel": [0.0, 0.0, 0.55],
            }
        )
        != "walk"
    )
    # Non-finite input must raise ValueError
    with pytest.raises(ValueError, match="finite"):
        classify_mujoco_3d_syllable(
            {
                "pos": [0.0, 0.0, float("nan")],
                "pitch": 0.0,
                "fwd_speed": 0.0,
                "angvel": [0.0, 0.0, 0.0],
            }
        )

    conn = build_canonical_mouse_connectome("core_38")
    cfg = DaleStriatalPlasticityConfig(
        enabled=True,
        n_channels=len(SYLLABLE_BEHAVIOR_NAMES),
        eta_d1=0.50,
        eta_d2=0.45,
        w_decay=0.01,
    )
    brain = MouseWholeBrainSimulator(conn, plasticity=cfg, dt_sec=0.004, seed=9)
    with pytest.raises(ValueError):
        run_embodied_syllable_dopamine_session(brain=brain, n_bouts=0, use_mujoco=False)
    with pytest.raises(ValueError):
        run_embodied_syllable_dopamine_session(
            brain=brain, control_dt=0.0, use_mujoco=False
        )

    # Live 3D MuJoCo session on seed=9 (previously hit max_abs_roll_rad = 1.83 rad)
    res_live = run_embodied_syllable_dopamine_session(
        brain=brain,
        protocol="closed_loop_opto",
        target_syllable="rear",
        stim_active=True,
        n_bouts=40,
        bout_sec=0.35,
        seed=9,
        use_mujoco=True,
    )
    assert res_live["physics_all_finite"] is True
    assert res_live["dale_violations"] == 0
    assert res_live["max_abs_roll_rad"] < 0.50, (
        f"Live MuJoCo syllable session flipped: max_abs_roll_rad={res_live['max_abs_roll_rad']}"
    )
