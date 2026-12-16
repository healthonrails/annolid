#!/usr/bin/env python3
"""Plasticity After Sign — Unified Zero-Shot Validation & Ablation Study.

Evaluates ONE Dale-compliant D1/D2 corticostriatal dopamine plasticity & active
basal-ganglia motor-gating mechanism (``DaleStriatalPlasticityConfig`` in
``annolid.simulation.mouse_brain``) zero-shot against TWO independent published
open-source mouse neuroscience benchmarks:

1. Zatka-Haas, Steinmetz, Carandini & Harris (2021, *eLife*):
   - 52-site (26 bilateral) dorsal-cortex optogenetic inactivation map (47,002 trials)
   - Timed optogenetic pulse double dissociation (VIS early vs. M2 late, 22,716 trials)
   - Emergent passive motor gating (solving *Sign Before Fit* Boundary #5 with
     ``fixed_decoder_gain=True``)
   - 5-condition mechanistic ablation matrix:
     (1) Dale D1/D2 (Plasticity After Sign)
     (2) Untrained Dale (Sign Before Fit, eta=0)
     (3) Free-Sign Plasticity (enforce_dale=False)
     (4) D1-Only / No-D2 Indirect (enable_d2_indirect=False)
     (5) Rewired Connectome + Dale D1/D2 (Maslov-Sneppen null connectome)
   - Live 26-DOF MuJoCo 2AFC & spiking LIF cross-verification.

2. Markowitz & Datta (2023, *Nature*):
   - Reward-free live 3D MuJoCo closed-loop opto-DA syllable reinforcement
     (pre -> stim1 -> stim2 -> post1 -> post2 washout) vs. ctrl, shuffled-DA,
     D1-Only, and Free-Sign controls across multiple target syllables & seeds.
   - Spontaneous fluctuating DLS dopamine causal transition-matrix lag kernel
     (lags -5..+5) comparing Dynamic (plasticity ON) vs. Static (eta=0) + live
     MuJoCo 3D confirmation.

Zero lesion data and zero Markowitz lag curves are ever seen during training.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Cap BLAS thread pools to avoid oversubscription across ProcessPoolExecutor workers
for _blas_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_blas_var, "1")

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

from annolid.simulation.mouse_brain import (  # noqa: E402
    DORSAL_CORTEX_LASER_REGIONS,
    SYLLABLE_BEHAVIOR_NAMES,
    DaleStriatalPlasticityConfig,
    MouseBrainState,
    MouseConnectome,
    MouseWholeBrainSimulator,
    OptogeneticPerturbation,
    build_canonical_mouse_connectome,
    build_dorsal_laser_spot_perturbations,
    project_dorsal_ccf_ml_ap,
    run_embodied_syllable_dopamine_session,
    run_embodied_visual_decision_trial,
)
from annolid.utils.atomic_io import atomic_write_json  # noqa: E402

OUT_DIR = REPO_ROOT / "output" / "plasticity_after_sign"
BENCH_PATH = OUT_DIR / "empirical_benchmarks.json"
RESULTS_PATH = OUT_DIR / "study_results.json"
DORSAL_REGIONS: Tuple[str, ...] = DORSAL_CORTEX_LASER_REGIONS


def _safe_corr(x: Sequence[float], y: Sequence[float]) -> Dict[str, Optional[float]]:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if xa.size < 3 or np.std(xa) < 1e-12 or np.std(ya) < 1e-12:
        return {
            "pearson_r": 0.0,
            "pearson_p": 1.0,
            "spearman_rho": 0.0,
            "spearman_p": 1.0,
        }
    pr, pp = stats.pearsonr(xa, ya)
    sr, sp = stats.spearmanr(xa, ya)
    return {
        "pearson_r": round(float(pr), 4),
        "pearson_p": float(pp),
        "spearman_rho": round(float(sr), 4),
        "spearman_p": float(sp),
    }


def _dorsal_ccf_ml_ap(conn: MouseConnectome) -> Dict[str, Tuple[float, float]]:
    return project_dorsal_ccf_ml_ap(conn, DORSAL_REGIONS)


def _laser_spot_perturbations(
    ml: float,
    ap: float,
    reg_ml_ap: Dict[str, Tuple[float, float]],
    *,
    sigma_mm: float = 0.85,
    hemisphere: str = "left",
    start_sec: float = 0.0,
    end_sec: float = 1e9,
    min_weight: float = 0.15,
) -> Tuple[OptogeneticPerturbation, ...]:
    return build_dorsal_laser_spot_perturbations(
        ml,
        ap,
        reg_ml_ap,
        sigma_mm=sigma_mm,
        hemisphere=hemisphere,
        start_sec=start_sec,
        end_sec=end_sec,
        min_weight=min_weight,
    )


def _hemi_brainstem_motor_drive(brain: MouseWholeBrainSimulator, h: int) -> float:
    a2i = brain.a2i
    tonic = brain.tonic_base
    return 0.50 * (
        float(brain.r_e[h, a2i["SCm"]]) - float(tonic[a2i["SCm"]])
    ) + 0.50 * (float(brain.r_e[h, a2i["MRN"]]) - float(tonic[a2i["MRN"]]))


def _run_2afc_trial(
    brain: MouseWholeBrainSimulator,
    cl: float,
    cr: float,
    state: MouseBrainState,
    *,
    perturbations: Sequence[OptogeneticPerturbation] = (),
    seed: int = 0,
    baseline_sec: float = 0.08,
    stim_dur_sec: float = 0.36,
    chunk_dt: float = 0.02,
    explore_std: float = 0.0,
    motor_thresh: float = 0.048,
    diff_thresh: float = 0.010,
    drift_noise: float = 0.015,
    stop_on_choice: bool = True,
) -> Tuple[str, Optional[float], float, float]:
    brain.reset(seed=seed, reset_plasticity=False)
    rng_t = np.random.default_rng(seed + 1337)
    n_base = max(1, int(round(baseline_sec / brain.dt_sec)))
    n_chunk = max(1, int(round(chunk_dt / brain.dt_sec)))
    brain.step({}, state=state, perturbations=perturbations, n_substeps=n_base)

    sens = {
        "left": {"LGd": 1.35 * cr, "SCs": 0.45 * cr},
        "right": {"LGd": 1.35 * cl, "SCs": 0.45 * cl},
    }
    acc_l = 0.0
    acc_r = 0.0
    choice = "nogo"
    rt: Optional[float] = None
    exp_bias = float(rng_t.normal(0.0, explore_std)) if explore_std > 0.0 else 0.0
    n_steps = int(round(stim_dur_sec / chunk_dt))

    for k in range(n_steps):
        if stop_on_choice and choice != "nogo":
            break
        brain.step(sens, state=state, perturbations=perturbations, n_substeps=n_chunk)
        dl = max(0.0, _hemi_brainstem_motor_drive(brain, 0))
        dr = max(0.0, _hemi_brainstem_motor_drive(brain, 1))
        acc_l = max(
            0.0,
            acc_l
            + dl * chunk_dt
            + float(rng_t.normal(0.0, drift_noise * math.sqrt(chunk_dt))),
        )
        acc_r = max(
            0.0,
            acc_r
            + dr * chunk_dt
            + float(rng_t.normal(0.0, drift_noise * math.sqrt(chunk_dt))),
        )
        if choice == "nogo":
            diff = (acc_l - acc_r) + exp_bias
            if diff > diff_thresh and (acc_l + max(0.0, exp_bias)) > motor_thresh:
                choice = "right"
                rt = round((k + 1) * chunk_dt, 3)
            elif -diff > diff_thresh and (acc_r + max(0.0, -exp_bias)) > motor_thresh:
                choice = "left"
                rt = round((k + 1) * chunk_dt, 3)
    return choice, rt, acc_l, acc_r


def _train_2afc_brain(
    brain: MouseWholeBrainSimulator,
    *,
    n_trials: int = 220,
    seed: int = 7,
    apply_plasticity: bool = True,
) -> Dict[str, Any]:
    """Train via purely behavioral 2AFC RPE + IBL side-debiasing (ZERO lesion data!)."""
    rng_tr = np.random.default_rng(seed + 1000)
    v_est = 0.25
    next_side = 0
    stim_hits: List[float] = []
    for tr in range(n_trials):
        # Standard IBL/Zatka-Haas behavioral shaping: high contrast early, then mixed contrasts
        if tr < 60:
            c = 0.54
        else:
            c = float(rng_tr.choice([0.54, 0.24, 0.54, 0.24, 0.0]))
        if c == 0.0:
            cl, cr, exp = 0.0, 0.0, "nogo"
        elif next_side == 0:
            cl, cr, exp = 0.0, c, "right"
        else:
            cl, cr, exp = c, 0.0, "left"
        explore = max(0.0, 0.030 * (1.0 - tr / 120.0))
        # Ramp motor threshold gradually from easy shaping (0.022) to full task (0.040)
        shaping_th = 0.022 + 0.018 * min(1.0, tr / 120.0)
        ch, _rt, _al, _ar = _run_2afc_trial(
            brain,
            cl,
            cr,
            MouseBrainState.active_engaged(),
            seed=seed * 500 + tr,
            explore_std=explore,
            motor_thresh=shaping_th,
            stop_on_choice=False,
        )
        if apply_plasticity and ch != "nogo":
            rew = 1.0 if ch == exp else -0.5
            rpe = (rew - v_est) if rew > 0.0 else rew
            v_est = 0.94 * v_est + 0.06 * max(0.0, rew)
            brain.apply_dopamine_rpe(rpe)
        if exp != "nogo":
            stim_hits.append(1.0 if ch == exp else 0.0)
            if ch == exp:
                next_side = 1 - next_side
    return {
        "n_trials": n_trials,
        "early_acc": round(float(np.mean(stim_hits[:30])) if stim_hits else 0.0, 4),
        "late_acc": round(float(np.mean(stim_hits[-30:])) if stim_hits else 0.0, 4),
        "dale_violations": int(brain.count_dale_violations()),
    }


def _evaluate_zatka_haas_condition(
    name: str,
    conn: MouseConnectome,
    cfg: DaleStriatalPlasticityConfig,
    bench_zh: Dict[str, Any],
    *,
    seeds: Sequence[int] = (7, 17, 27),
    apply_plasticity: bool = True,
    n_eval_trials: int = 24,
    run_pulses: bool = False,
) -> Tuple[Dict[str, Any], List[Tuple[MouseWholeBrainSimulator, float]]]:
    c26 = np.asarray(bench_zh["coords_26_ml_ap"], dtype=np.float64)
    emp26_eq = np.asarray(bench_zh["sym26_eq_dcontra"], dtype=np.float64)
    emp26_uni = np.asarray(bench_zh["sym26_uni_dcontra"], dtype=np.float64)
    emp26_ng = np.asarray(bench_zh["sym26_uni_dnogo"], dtype=np.float64)
    emp_reg = bench_zh["region_summary_core38"]
    reg_ml_ap = _dorsal_ccf_ml_ap(conn)

    per_seed_records: List[Dict[str, Any]] = []
    sim26_eq_all = []
    sim26_uni_all = []
    sim26_ng_all = []
    sim10_eq_all = []
    sim10_uni_all = []
    pulse_all: Dict[str, List[List[float]]] = {
        k: [] for k in ("VIS", "M2", "S1", "RSP")
    }
    trained_brains: List[Tuple[MouseWholeBrainSimulator, float]] = []

    for sd in seeds:
        brain = MouseWholeBrainSimulator(
            conn, plasticity=cfg, dt_sec=0.004, seed=sd, noise_std=0.06
        )
        tr_stats = _train_2afc_brain(
            brain, n_trials=220, seed=sd, apply_plasticity=apply_plasticity
        )

        # Calibrate single scalar motor threshold strictly from non-laser baseline
        # (matches ~90% unilateral 0.54 & avoids 0-contrast false alarms; ZERO lesion data!)
        v_r = [
            _run_2afc_trial(
                brain,
                0.0,
                0.54,
                MouseBrainState.active_engaged(),
                seed=sd * 1000 + 10 + i,
                motor_thresh=9.9,
                stop_on_choice=False,
            )[2]
            for i in range(16)
        ]
        v_l = [
            _run_2afc_trial(
                brain,
                0.54,
                0.0,
                MouseBrainState.active_engaged(),
                seed=sd * 1000 + 30 + i,
                motor_thresh=9.9,
                stop_on_choice=False,
            )[3]
            for i in range(16)
        ]
        v_0 = [
            _run_2afc_trial(
                brain,
                0.0,
                0.0,
                MouseBrainState.active_engaged(),
                seed=sd * 1000 + 50 + i,
                motor_thresh=9.9,
                stop_on_choice=False,
            )[2]
            for i in range(16)
        ]
        # Identical non-laser baseline threshold calibration across all conditions
        m_th = max(
            0.036,
            float(np.percentile(v_r + v_l, 15)),
            float(np.percentile(v_0, 95)) + 0.012,
        )

        # Baseline behavioral metrics (Active R, Active L, Equal, Zero-Contrast, Passive)
        base_r = [
            _run_2afc_trial(
                brain,
                0.0,
                0.54,
                MouseBrainState.active_engaged(),
                seed=sd * 2000 + i,
                motor_thresh=m_th,
            )[0]
            for i in range(n_eval_trials)
        ]
        base_l = [
            _run_2afc_trial(
                brain,
                0.54,
                0.0,
                MouseBrainState.active_engaged(),
                seed=sd * 2000 + 100 + i,
                motor_thresh=m_th,
            )[0]
            for i in range(n_eval_trials)
        ]
        base_eq = [
            _run_2afc_trial(
                brain,
                0.54,
                0.54,
                MouseBrainState.active_engaged(),
                seed=sd * 2000 + 200 + i,
                motor_thresh=m_th,
            )[0]
            for i in range(n_eval_trials)
        ]
        base_0 = [
            _run_2afc_trial(
                brain,
                0.0,
                0.0,
                MouseBrainState.active_engaged(),
                seed=sd * 2000 + 300 + i,
                motor_thresh=m_th,
            )[0]
            for i in range(n_eval_trials)
        ]
        base_pas = [
            _run_2afc_trial(
                brain,
                0.0,
                1.0,
                MouseBrainState.passive(),
                seed=sd * 2000 + 400 + i,
                motor_thresh=m_th,
            )[0]
            for i in range(n_eval_trials)
        ]

        b_r_right = base_r.count("right") / n_eval_trials
        b_r_ng = base_r.count("nogo") / n_eval_trials
        b_l_left = base_l.count("left") / n_eval_trials
        b_l_ng = base_l.count("nogo") / n_eval_trials
        b_eq_right = base_eq.count("right") / n_eval_trials
        b_eq_left = base_eq.count("left") / n_eval_trials
        b_0_nogo = base_0.count("nogo") / n_eval_trials
        b_pas_nogo = base_pas.count("nogo") / n_eval_trials

        # 26 symmetrized (=52 bilateral) spatial coordinates (pool Left-hemi + Right-hemi laser spots!)
        s26_eq = np.zeros(26, dtype=np.float64)
        s26_uni = np.zeros(26, dtype=np.float64)
        s26_ng = np.zeros(26, dtype=np.float64)
        for s_idx in range(26):
            ml, ap = float(c26[s_idx, 0]), float(c26[s_idx, 1])
            perts_l = _laser_spot_perturbations(ml, ap, reg_ml_ap, hemisphere="left")
            perts_r = _laser_spot_perturbations(ml, ap, reg_ml_ap, hemisphere="right")
            eq_l = [
                _run_2afc_trial(
                    brain,
                    0.54,
                    0.54,
                    MouseBrainState.active_engaged(),
                    perturbations=perts_l,
                    seed=sd * 3000 + i,
                    motor_thresh=m_th,
                )[0]
                for i in range(n_eval_trials)
            ]
            eq_r = [
                _run_2afc_trial(
                    brain,
                    0.54,
                    0.54,
                    MouseBrainState.active_engaged(),
                    perturbations=perts_r,
                    seed=sd * 3000 + 100 + i,
                    motor_thresh=m_th,
                )[0]
                for i in range(n_eval_trials)
            ]
            u_l = [
                _run_2afc_trial(
                    brain,
                    0.0,
                    0.54,
                    MouseBrainState.active_engaged(),
                    perturbations=perts_l,
                    seed=sd * 4000 + i,
                    motor_thresh=m_th,
                )[0]
                for i in range(n_eval_trials)
            ]
            u_r = [
                _run_2afc_trial(
                    brain,
                    0.54,
                    0.0,
                    MouseBrainState.active_engaged(),
                    perturbations=perts_r,
                    seed=sd * 4000 + 100 + i,
                    motor_thresh=m_th,
                )[0]
                for i in range(n_eval_trials)
            ]
            s26_eq[s_idx] = 0.5 * (
                (eq_l.count("right") / n_eval_trials - b_eq_right)
                + (eq_r.count("left") / n_eval_trials - b_eq_left)
            )
            s26_uni[s_idx] = 0.5 * (
                (u_l.count("right") / n_eval_trials - b_r_right)
                + (u_r.count("left") / n_eval_trials - b_l_left)
            )
            s26_ng[s_idx] = 0.5 * (
                (u_l.count("nogo") / n_eval_trials - b_r_ng)
                + (u_r.count("nogo") / n_eval_trials - b_l_ng)
            )

        # Pure unsmoothed single-region silencing across all 10 dorsal regions
        s10_eq = np.zeros(len(DORSAL_REGIONS), dtype=np.float64)
        s10_uni = np.zeros(len(DORSAL_REGIONS), dtype=np.float64)
        for r_i, reg in enumerate(DORSAL_REGIONS):
            pl = (
                OptogeneticPerturbation(
                    region=reg, mode="silence", hemisphere="left", strength=1.0
                ),
            )
            pr = (
                OptogeneticPerturbation(
                    region=reg, mode="silence", hemisphere="right", strength=1.0
                ),
            )
            eq_l = [
                _run_2afc_trial(
                    brain,
                    0.54,
                    0.54,
                    MouseBrainState.active_engaged(),
                    perturbations=pl,
                    seed=sd * 3000 + i,
                    motor_thresh=m_th,
                )[0]
                for i in range(n_eval_trials)
            ]
            eq_r = [
                _run_2afc_trial(
                    brain,
                    0.54,
                    0.54,
                    MouseBrainState.active_engaged(),
                    perturbations=pr,
                    seed=sd * 3000 + 100 + i,
                    motor_thresh=m_th,
                )[0]
                for i in range(n_eval_trials)
            ]
            u_l = [
                _run_2afc_trial(
                    brain,
                    0.0,
                    0.54,
                    MouseBrainState.active_engaged(),
                    perturbations=pl,
                    seed=sd * 4000 + i,
                    motor_thresh=m_th,
                )[0]
                for i in range(n_eval_trials)
            ]
            u_r = [
                _run_2afc_trial(
                    brain,
                    0.54,
                    0.0,
                    MouseBrainState.active_engaged(),
                    perturbations=pr,
                    seed=sd * 4000 + 100 + i,
                    motor_thresh=m_th,
                )[0]
                for i in range(n_eval_trials)
            ]
            s10_eq[r_i] = 0.5 * (
                (eq_l.count("right") / n_eval_trials - b_eq_right)
                + (eq_r.count("left") / n_eval_trials - b_eq_left)
            )
            s10_uni[r_i] = 0.5 * (
                (u_l.count("right") / n_eval_trials - b_r_right)
                + (u_r.count("left") / n_eval_trials - b_l_left)
            )

        if run_pulses:
            # Compute matched 0.26 s non-laser baselines ONCE per seed (hoisted out of 4x5 pulse loop)
            bl0 = [
                _run_2afc_trial(
                    brain,
                    0.0,
                    0.54,
                    MouseBrainState.active_engaged(),
                    seed=sd * 5000 + i,
                    motor_thresh=m_th,
                    stim_dur_sec=0.26,
                )[0]
                for i in range(n_eval_trials)
            ]
            br0 = [
                _run_2afc_trial(
                    brain,
                    0.54,
                    0.0,
                    MouseBrainState.active_engaged(),
                    seed=sd * 5000 + 100 + i,
                    motor_thresh=m_th,
                    stim_dur_sec=0.26,
                )[0]
                for i in range(n_eval_trials)
            ]
            bl0_right = bl0.count("right")
            br0_left = br0.count("left")
            # Timed 50 ms laser spot pulses at canonical Zatka-Haas coordinates:
            # VIS=(2.5,-3.0), M2=(1.0,+2.0), S1=(2.5,0.0), RSP=(0.5,-2.0)
            pulse_bins = [
                (0.00, 0.05),
                (0.05, 0.10),
                (0.10, 0.15),
                (0.15, 0.20),
                (0.20, 0.25),
            ]
            # Calibrate RT window (~240ms) matching Zatka-Haas's median 230ms RT
            for site_lbl, (ml_p, ap_p) in [
                ("VIS", (2.5, -3.0)),
                ("M2", (1.0, 2.0)),
                ("S1", (2.5, 0.0)),
                ("RSP", (0.5, -2.0)),
            ]:
                vals = []
                for lo, hi in pulse_bins:
                    pl = _laser_spot_perturbations(
                        ml_p,
                        ap_p,
                        reg_ml_ap,
                        hemisphere="left",
                        start_sec=0.08 + lo,
                        end_sec=0.08 + hi,
                    )
                    pr = _laser_spot_perturbations(
                        ml_p,
                        ap_p,
                        reg_ml_ap,
                        hemisphere="right",
                        start_sec=0.08 + lo,
                        end_sec=0.08 + hi,
                    )
                    ul = [
                        _run_2afc_trial(
                            brain,
                            0.0,
                            0.54,
                            MouseBrainState.active_engaged(),
                            perturbations=pl,
                            seed=sd * 5000 + i,
                            motor_thresh=m_th,
                            stim_dur_sec=0.26,
                        )[0]
                        for i in range(n_eval_trials)
                    ]
                    ur = [
                        _run_2afc_trial(
                            brain,
                            0.54,
                            0.0,
                            MouseBrainState.active_engaged(),
                            perturbations=pr,
                            seed=sd * 5000 + 100 + i,
                            motor_thresh=m_th,
                            stim_dur_sec=0.26,
                        )[0]
                        for i in range(n_eval_trials)
                    ]
                    dc = 0.5 * (
                        (ul.count("right") - bl0_right) / n_eval_trials
                        + (ur.count("left") - br0_left) / n_eval_trials
                    )
                    vals.append(float(dc))
                pulse_all[site_lbl].append(vals)

        sim26_eq_all.append(s26_eq)
        sim26_uni_all.append(s26_uni)
        sim26_ng_all.append(s26_ng)
        sim10_eq_all.append(s10_eq)
        sim10_uni_all.append(s10_uni)
        trained_brains.append((brain, m_th))
        per_seed_records.append(
            {
                "seed": sd,
                "train": tr_stats,
                "motor_thresh": round(m_th, 4),
                "active_uni_acc": round(0.5 * (b_r_right + b_l_left), 4),
                "active_zero_nogo": round(b_0_nogo, 4),
                "passive_full_contrast_nogo": round(b_pas_nogo, 4),
                "corr26_eq": _safe_corr(s26_eq, emp26_eq),
                "corr26_uni": _safe_corr(s26_uni, emp26_uni),
                "corr26_nogo": _safe_corr(s26_ng, emp26_ng),
            }
        )

    mean26_eq = np.mean(sim26_eq_all, axis=0)
    mean26_uni = np.mean(sim26_uni_all, axis=0)
    mean26_ng = np.mean(sim26_ng_all, axis=0)
    mean10_eq = np.mean(sim10_eq_all, axis=0)
    mean10_uni = np.mean(sim10_uni_all, axis=0)

    emp10_eq = [emp_reg[r]["eq_dcontra"] for r in DORSAL_REGIONS]
    emp10_uni = [emp_reg[r]["uni_dcontra"] for r in DORSAL_REGIONS]
    # Also compute 9-region (excluding VISpm which has 0 direct Allen -> CP edge)
    idx9 = [i for i, r in enumerate(DORSAL_REGIONS) if r != "VISpm"]

    out: Dict[str, Any] = {
        "condition": name,
        "dale_violations_mean": float(
            np.mean([r["train"]["dale_violations"] for r in per_seed_records])
        ),
        "active_uni_acc_mean": round(
            float(np.mean([r["active_uni_acc"] for r in per_seed_records])), 4
        ),
        "active_zero_nogo_mean": round(
            float(np.mean([r["active_zero_nogo"] for r in per_seed_records])), 4
        ),
        "passive_full_contrast_nogo_mean": round(
            float(np.mean([r["passive_full_contrast_nogo"] for r in per_seed_records])),
            4,
        ),
        "spatial_26_eq_corr": _safe_corr(mean26_eq, emp26_eq),
        "spatial_26_uni_corr": _safe_corr(mean26_uni, emp26_uni),
        "spatial_26_nogo_corr": _safe_corr(mean26_ng, emp26_ng),
        "region_10_eq_corr": _safe_corr(mean10_eq, emp10_eq),
        "region_10_uni_corr": _safe_corr(mean10_uni, emp10_uni),
        "region_9_connected_uni_corr": _safe_corr(
            [mean10_uni[i] for i in idx9], [emp10_uni[i] for i in idx9]
        ),
        "mean26_eq": [round(float(v), 4) for v in mean26_eq],
        "mean26_uni": [round(float(v), 4) for v in mean26_uni],
        "mean26_nogo": [round(float(v), 4) for v in mean26_ng],
        "mean10_by_region": {
            r: {
                "eq_dcontra": round(float(mean10_eq[i]), 4),
                "uni_dcontra": round(float(mean10_uni[i]), 4),
            }
            for i, r in enumerate(DORSAL_REGIONS)
        },
        "per_seed": per_seed_records,
    }
    if run_pulses:
        out["pulse_50ms_bins"] = {
            k: [round(float(v), 4) for v in np.mean(vs, axis=0)]
            for k, vs in pulse_all.items()
            if vs
        }
    return out, trained_brains


def _run_embodied_mujoco_2afc_verification(
    trained_brain: MouseWholeBrainSimulator, conn: MouseConnectome
) -> Dict[str, Any]:
    """Verify trained Dale D1/D2 brain directly in live 26-DOF MuJoCo physics (fixed_decoder_gain=True)."""
    reg_ml_ap = _dorsal_ccf_ml_ap(conn)
    vis_perts = _laser_spot_perturbations(2.5, -3.0, reg_ml_ap, hemisphere="left")
    m2_perts = _laser_spot_perturbations(1.0, 2.0, reg_ml_ap, hemisphere="left")
    s1_perts = _laser_spot_perturbations(2.5, 0.0, reg_ml_ap, hemisphere="left")

    cases = [
        ("active_intact", MouseBrainState.active_engaged(), (), 0.0, 0.54),
        (
            "active_left_vis_silenced",
            MouseBrainState.active_engaged(),
            vis_perts,
            0.0,
            0.54,
        ),
        (
            "active_left_m2_silenced",
            MouseBrainState.active_engaged(),
            m2_perts,
            0.0,
            0.54,
        ),
        (
            "active_left_s1_silenced",
            MouseBrainState.active_engaged(),
            s1_perts,
            0.0,
            0.54,
        ),
        ("passive_full_contrast_intact", MouseBrainState.passive(), (), 0.0, 1.0),
    ]
    results: Dict[str, Any] = {}
    for label, st, perts, cl, cr in cases:
        trials = [
            run_embodied_visual_decision_trial(
                contrast_left=cl,
                contrast_right=cr,
                state=st,
                perturbations=perts,
                brain=trained_brain,
                duration_sec=1.0,
                seed=700 + i,
            )
            for i in range(6)
        ]
        chs = [t["choice"] for t in trials]
        results[label] = {
            "n_trials": len(trials),
            "p_right": round(chs.count("right") / len(trials), 4),
            "p_left": round(chs.count("left") / len(trials), 4),
            "p_nogo": round(chs.count("nogo") / len(trials), 4),
            "mean_end_yaw_rad": round(
                float(np.mean([t["end_yaw_rad"] for t in trials])), 4
            ),
            "max_abs_roll_rad": round(
                float(max(t["max_abs_roll_rad"] for t in trials)), 4
            ),
            "all_finite": all(bool(t["physics_all_finite"]) for t in trials),
            "dale_violations": int(max(t["dale_violations"] for t in trials)),
        }

    # Spiking LIF cross-check: verify passive D2 brake + 0 Dale violations in spiking mode!
    lif_cfg = DaleStriatalPlasticityConfig(
        enabled=True,
        n_channels=1,
        d1_snr_gain=1.35,
        d2_gpe_gain=1.45,
        gpe_snr_gain=1.35,
        snr_motor_gate_gain=0.85,
        passive_d2_brake=1.25,
    )
    lif_brain = MouseWholeBrainSimulator(
        conn, dynamics="spiking_lif", plasticity=lif_cfg, seed=7
    )
    lif_brain.step(
        {"left": {"LGd": 1.35, "SCs": 0.45}},
        state=MouseBrainState.active_engaged(),
        n_substeps=100,
    )
    lif_act_snr = float(lif_brain.r_e[0, lif_brain.a2i["SNr"]])
    lif_act_d2 = float(lif_brain.r_d2[0, 0])
    lif_brain.reset(seed=7)
    lif_brain.step(
        {"left": {"LGd": 1.35, "SCs": 0.45}},
        state=MouseBrainState.passive(),
        n_substeps=100,
    )
    lif_pas_snr = float(lif_brain.r_e[0, lif_brain.a2i["SNr"]])
    lif_pas_d2 = float(lif_brain.r_d2[0, 0])
    results["spiking_lif_crosscheck"] = {
        "dale_violations": int(lif_brain.count_dale_violations()),
        "total_spikes": int(lif_brain.total_spikes),
        "active_d2": round(lif_act_d2, 4),
        "passive_d2": round(lif_pas_d2, 4),
        "active_snr": round(lif_act_snr, 4),
        "passive_snr": round(lif_pas_snr, 4),
    }
    return results


def _run_markowitz_closed_loop_suite(
    conn: MouseConnectome,
    bench_mk: Dict[str, Any],
    *,
    use_mujoco_all: bool = True,
) -> Dict[str, Any]:
    """Run live 3D MuJoCo pre->stim1->stim2->post1->post2 syllable opto-DA suite & ablations."""
    targets = ("rear", "turn_left", "groom")
    n_syl = len(SYLLABLE_BEHAVIOR_NAMES)
    conditions = [
        (
            "dale_d1_d2_opto",
            "closed_loop_opto",
            DaleStriatalPlasticityConfig(
                enabled=True,
                n_channels=n_syl,
                eta_d1=0.45,
                eta_d2=0.40,
                eta_ctx_mos=0.0,
                w_decay=0.015,
            ),
        ),
        (
            "ctrl_no_da",
            "ctrl",
            DaleStriatalPlasticityConfig(
                enabled=True,
                n_channels=n_syl,
                eta_d1=0.45,
                eta_d2=0.40,
                eta_ctx_mos=0.0,
                w_decay=0.015,
            ),
        ),
        (
            "shuffled_opto",
            "shuffled_opto",
            DaleStriatalPlasticityConfig(
                enabled=True,
                n_channels=n_syl,
                eta_d1=0.45,
                eta_d2=0.40,
                eta_ctx_mos=0.0,
                w_decay=0.015,
            ),
        ),
        (
            "d1_only_no_d2",
            "closed_loop_opto",
            DaleStriatalPlasticityConfig(
                enabled=True,
                n_channels=n_syl,
                enable_d2_indirect=False,
                eta_d1=0.45,
                eta_d2=0.0,
                eta_ctx_mos=0.0,
                w_decay=0.015,
            ),
        ),
        (
            "free_sign_no_dale",
            "closed_loop_opto",
            DaleStriatalPlasticityConfig(
                enabled=True,
                n_channels=n_syl,
                enforce_dale=False,
                eta_d1=0.45,
                eta_d2=0.40,
                eta_ctx_mos=0.0,
                w_decay=0.015,
            ),
        ),
    ]

    emp_learners = bench_mk["closed_loop_timecourse"]["snc_learners"]
    # Map Markowitz 5 stages: pre (sess 0), stim1 (1), stim2 (2), post1 (3), post2 (4)
    emp_curve = [
        next(x["mean_log2_fc"] for x in emp_learners if x["session_number"] == s)
        for s in (0, 1, 2, 3, 4)
    ]

    out: Dict[str, Any] = {
        "empirical_learners_log2fc_pre_stim_post": [
            round(float(v), 4) for v in emp_curve
        ],
        "conditions": {},
    }

    for cname, proto, cfg in conditions:
        # Match MuJoCo physics across all conditions by default so ablations are apples-to-apples
        use_mj = bool(use_mujoco_all)
        stage_ratios: Dict[str, List[float]] = {
            k: [] for k in ("pre", "stim1", "stim2", "post1", "post2")
        }
        stage_log2: Dict[str, List[float]] = {
            k: [] for k in ("pre", "stim1", "stim2", "post1", "post2")
        }
        fidelities: List[float] = []
        max_rolls: List[float] = []
        dale_viols: List[int] = []
        all_fin = True

        for t_idx, tgt in enumerate(targets):
            for rep in range(2):
                sd = 100 + t_idx * 17 + rep * 31
                brain = MouseWholeBrainSimulator(
                    conn, plasticity=cfg, dt_sec=0.004, seed=sd
                )
                stages = [
                    ("pre", False, 36),
                    ("stim1", True, 36),
                    ("stim2", True, 36),
                    ("post1", False, 36),
                    ("post2", False, 36),
                ]
                base_u = None
                for st_i, (st_name, st_on, nb) in enumerate(stages):
                    res = run_embodied_syllable_dopamine_session(
                        brain=brain,
                        protocol=proto,
                        target_syllable=tgt,
                        stim_active=st_on,
                        n_bouts=nb,
                        bout_sec=0.36,
                        seed=sd * 10 + st_i,
                        use_mujoco=use_mj,
                    )
                    u = max(0.02, float(res["target_usage"]))
                    if st_name == "pre":
                        base_u = u
                    assert base_u is not None
                    ratio = u / base_u
                    stage_ratios[st_name].append(ratio)
                    stage_log2[st_name].append(math.log2(ratio))
                    if use_mj:
                        fidelities.append(
                            float(
                                np.mean(
                                    [
                                        a == b
                                        for a, b in zip(
                                            res["chosen_syllables"],
                                            res["observed_syllables"],
                                        )
                                    ]
                                )
                            )
                        )
                        max_rolls.append(float(res["max_abs_roll_rad"]))
                        all_fin = all_fin and bool(res["physics_all_finite"])
                    dale_viols.append(int(res["dale_violations"]))

        curve_log2 = [
            round(float(np.mean(stage_log2[k])), 4)
            for k in ("pre", "stim1", "stim2", "post1", "post2")
        ]
        curve_ratio = [
            round(float(np.mean(stage_ratios[k])), 4)
            for k in ("pre", "stim1", "stim2", "post1", "post2")
        ]
        out["conditions"][cname] = {
            "use_mujoco": use_mj,
            "n_mice": len(targets) * 2,
            "stage_names": ["pre", "stim1", "stim2", "post1", "post2"],
            "mean_log2_fc": curve_log2,
            "mean_fold_change": curve_ratio,
            "stim_mean_fold_change": round(0.5 * (curve_ratio[1] + curve_ratio[2]), 4),
            "post_retention_fold_change": round(
                0.5 * (curve_ratio[3] + curve_ratio[4]), 4
            ),
            "timecourse_corr_vs_markowitz": _safe_corr(curve_log2, emp_curve),
            "mujoco_3d_fidelity": round(float(np.mean(fidelities)), 4)
            if fidelities
            else None,
            "max_abs_roll_rad": round(float(max(max_rolls)), 4) if max_rolls else None,
            "physics_all_finite": all_fin if use_mj else None,
            "dale_violations_max": int(max(dale_viols)) if dale_viols else 0,
        }
    return out


def _run_markowitz_spontaneous_lag_suite(
    conn: MouseConnectome, bench_mk: Dict[str, Any]
) -> Dict[str, Any]:
    """Compute spontaneous DLS dopamine transition-matrix causal lag curves (lags -5..+5)."""
    lags = list(range(-5, 6))
    emp_dyn = [
        bench_mk["rl_lag_curve_r_tm"]["dynamic"][str(lag)]["mean"] for lag in lags
    ]
    emp_sta = [
        bench_mk["rl_lag_curve_r_tm"]["static"][str(lag)]["mean"] for lag in lags
    ]
    s2i = {s: i for i, s in enumerate(SYLLABLE_BEHAVIOR_NAMES)}
    n_syl = len(SYLLABLE_BEHAVIOR_NAMES)

    def eval_lag(
        cfg: DaleStriatalPlasticityConfig,
        *,
        n_seeds: int = 12,
        n_bouts: int = 360,
        win: int = 20,
        use_mujoco: bool = False,
    ) -> Dict[str, Any]:
        lag_corrs: Dict[int, List[float]] = {lag: [] for lag in lags}
        dale_v = []
        for sd in range(n_seeds):
            brain = MouseWholeBrainSimulator(
                conn, plasticity=cfg, dt_sec=0.004, seed=300 + sd
            )
            res = run_embodied_syllable_dopamine_session(
                brain=brain,
                protocol="spontaneous_da",
                n_bouts=n_bouts,
                bout_sec=0.35,
                spontaneous_da_std=0.85,
                selection_beta=3.8,
                seed=400 + sd,
                use_mujoco=use_mujoco,
            )
            dale_v.append(int(res["dale_violations"]))
            seq = [s2i[s] for s in res["observed_syllables"]]
            probs = res["prob_history"]
            n_win = n_bouts // win
            t_emp = []
            t_hat = []
            for w in range(n_win):
                s0, s1 = w * win, (w + 1) * win
                mat = np.zeros((n_syl, n_syl), dtype=np.float64)
                for t in range(s0, s1 - 1):
                    mat[seq[t], seq[t + 1]] += 1.0
                mat = np.divide(mat, np.maximum(mat.sum(axis=1, keepdims=True), 1.0))
                t_emp.append(mat.ravel())
                p_end = probs[s1 - 1]
                t_hat.append(np.tile(p_end[None, :], (n_syl, 1)).ravel())
            t_emp_a = np.asarray(t_emp)
            t_hat_a = np.asarray(t_hat)
            t_emp_d = t_emp_a - t_emp_a.mean(axis=0, keepdims=True)
            t_hat_d = t_hat_a - t_hat_a.mean(axis=0, keepdims=True)
            for lag in lags:
                cs = []
                for w in range(n_win):
                    wt = w + lag
                    if 0 <= wt < n_win:
                        x, y = t_hat_d[w], t_emp_d[wt]
                        if np.std(x) > 1e-8 and np.std(y) > 1e-8:
                            cs.append(float(np.corrcoef(x, y)[0, 1]))
                if cs:
                    lag_corrs[lag].append(float(np.mean(cs)))
        curve = [
            round(float(np.mean(lag_corrs[lag])) if lag_corrs[lag] else 0.0, 4)
            for lag in lags
        ]
        future_mean = float(np.mean([curve[lags.index(lag)] for lag in (1, 2, 3)]))
        past_mean = float(np.mean([curve[lags.index(lag)] for lag in (-3, -2, -1)]))
        return {
            "lags": lags,
            "r_tm_curve": curve,
            "lag_0": curve[lags.index(0)],
            "lag_plus1": curve[lags.index(1)],
            "lag_plus2": curve[lags.index(2)],
            "lag_minus1": curve[lags.index(-1)],
            "causal_asymmetry_future_minus_past": round(future_mean - past_mean, 4),
            "corr_vs_emp_dynamic": _safe_corr(curve, emp_dyn),
            "dale_violations_max": int(max(dale_v)) if dale_v else 0,
        }

    dyn_cfg = DaleStriatalPlasticityConfig(
        enabled=True,
        n_channels=n_syl,
        eta_d1=0.55,
        eta_d2=0.50,
        eta_ctx_mos=0.0,
        w_decay=0.025,
        tau_elig_sec=0.35,
    )
    sta_cfg = DaleStriatalPlasticityConfig(
        enabled=True,
        n_channels=n_syl,
        eta_d1=0.0,
        eta_d2=0.0,
        eta_ctx_mos=0.0,
        w_decay=0.025,
        tau_elig_sec=0.35,
    )
    d1_cfg = DaleStriatalPlasticityConfig(
        enabled=True,
        n_channels=n_syl,
        enable_d2_indirect=False,
        eta_d1=0.55,
        eta_d2=0.0,
        eta_ctx_mos=0.0,
        w_decay=0.025,
        tau_elig_sec=0.35,
    )
    fs_cfg = DaleStriatalPlasticityConfig(
        enabled=True,
        n_channels=n_syl,
        enforce_dale=False,
        eta_d1=0.55,
        eta_d2=0.50,
        eta_ctx_mos=0.0,
        w_decay=0.025,
        tau_elig_sec=0.35,
    )

    return {
        "lags": lags,
        "empirical_dynamic": [round(float(v), 4) for v in emp_dyn],
        "empirical_static": [round(float(v), 4) for v in emp_sta],
        "sim_dynamic_dale": eval_lag(
            dyn_cfg, n_seeds=12, n_bouts=360, win=20, use_mujoco=False
        ),
        "sim_static_no_plasticity": eval_lag(
            sta_cfg, n_seeds=12, n_bouts=360, win=20, use_mujoco=False
        ),
        "sim_d1_only": eval_lag(
            d1_cfg, n_seeds=12, n_bouts=360, win=20, use_mujoco=False
        ),
        "sim_free_sign": eval_lag(
            fs_cfg, n_seeds=12, n_bouts=360, win=20, use_mujoco=False
        ),
        "sim_dynamic_live_mujoco_3d": eval_lag(
            dyn_cfg, n_seeds=3, n_bouts=180, win=15, use_mujoco=True
        ),
    }


def _zh_worker(
    args: Tuple[str, bool, DaleStriatalPlasticityConfig, Dict[str, Any], bool, bool],
) -> Tuple[str, Dict[str, Any]]:
    cname, use_rewired, cfg_use, bench_zh, do_pl, do_p = args
    conn = build_canonical_mouse_connectome("core_38")
    if use_rewired:
        conn = conn.make_null("rewired", seed=42)
    res_c, _ = _evaluate_zatka_haas_condition(
        cname,
        conn,
        cfg_use,
        bench_zh,
        seeds=(7, 17, 27),
        apply_plasticity=do_pl,
        n_eval_trials=20,
        run_pulses=do_p,
    )
    return cname, res_c


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Plasticity After Sign zero-shot benchmark & ablation suite."
    )
    parser.add_argument(
        "--bench-path",
        type=Path,
        default=BENCH_PATH,
        help="Path to empirical_benchmarks.json.",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=RESULTS_PATH,
        help="Output path for study_results.json.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(5, os.cpu_count() or 1),
        help="Worker processes for Experiment 1 (use 1 for sequential execution).",
    )
    parser.add_argument(
        "--no-mujoco",
        action="store_true",
        help="Disable live MuJoCo physics in Experiment 2A (fast kinematic mode).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = _parse_args(argv)
    bench_path = args.bench_path.expanduser().resolve()
    out_json = args.out_json.expanduser().resolve()
    if not bench_path.is_file():
        raise FileNotFoundError(
            f"Empirical benchmark cache not found: {bench_path}. "
            "Ensure Zatka-Haas (2021) and Markowitz & Datta (2023) summary JSON is generated first."
        )
    out_json.parent.mkdir(parents=True, exist_ok=True)
    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    conn_intact = build_canonical_mouse_connectome("core_38")

    base_cfg = DaleStriatalPlasticityConfig(
        enabled=True,
        n_channels=1,
        eta_d1=0.65,
        eta_d2=0.55,
        eta_ctx_mos=1.10,
        w_decay=0.004,
        d1_snr_gain=1.35,
        d2_gpe_gain=1.45,
        gpe_snr_gain=1.35,
        snr_motor_gate_gain=0.85,
        passive_d2_brake=1.25,
        baseline_w_scale=1.0,
        max_plastic_weight=0.90,
    )
    untrained_cfg = DaleStriatalPlasticityConfig(
        enabled=True,
        n_channels=1,
        eta_d1=0.0,
        eta_d2=0.0,
        eta_ctx_mos=0.0,
        w_decay=0.0,
        d1_snr_gain=1.35,
        d2_gpe_gain=1.45,
        gpe_snr_gain=1.35,
        snr_motor_gate_gain=0.85,
        passive_d2_brake=1.25,
    )
    freesign_cfg = DaleStriatalPlasticityConfig(
        enabled=True,
        n_channels=1,
        enforce_dale=False,
        eta_d1=0.65,
        eta_d2=0.55,
        eta_ctx_mos=1.10,
        w_decay=0.004,
        d1_snr_gain=1.35,
        d2_gpe_gain=1.45,
        gpe_snr_gain=1.35,
        snr_motor_gate_gain=0.85,
        passive_d2_brake=1.25,
        max_plastic_weight=0.90,
    )
    d1only_cfg = DaleStriatalPlasticityConfig(
        enabled=True,
        n_channels=1,
        enable_d2_indirect=False,
        eta_d1=0.65,
        eta_d2=0.0,
        eta_ctx_mos=1.10,
        w_decay=0.004,
        d1_snr_gain=1.35,
        d2_gpe_gain=0.0,
        gpe_snr_gain=0.0,
        snr_motor_gate_gain=0.85,
        passive_d2_brake=0.0,
        max_plastic_weight=0.90,
    )

    print(
        "=== EXPERIMENT 1: ZATKA-HAAS (2021) ZERO-SHOT 52-SITE + ABLATIONS ===",
        flush=True,
    )
    jobs = [
        ("dale_d1_d2_intact", False, base_cfg, bench["zatka_haas_2021"], True, True),
        (
            "untrained_dale_sbf",
            False,
            untrained_cfg,
            bench["zatka_haas_2021"],
            False,
            False,
        ),
        (
            "free_sign_no_dale",
            False,
            freesign_cfg,
            bench["zatka_haas_2021"],
            True,
            False,
        ),
        ("d1_only_no_d2", False, d1only_cfg, bench["zatka_haas_2021"], True, False),
        (
            "rewired_plus_dale_d1_d2",
            True,
            base_cfg,
            bench["zatka_haas_2021"],
            True,
            False,
        ),
    ]
    zh_results: Dict[str, Any] = {}
    n_workers = max(1, int(args.workers))
    if n_workers == 1:
        worker_iter = [_zh_worker(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            worker_iter = list(ex.map(_zh_worker, jobs))
    for cname, res_c in worker_iter:
        zh_results[cname] = res_c
        print(
            f"  [{cname}]: acc={res_c['active_uni_acc_mean']:.3f} | "
            f"uni26={res_c['spatial_26_uni_corr']} | eq26={res_c['spatial_26_eq_corr']} | "
            f"9reg={res_c['region_9_connected_uni_corr']['pearson_r']:+.3f} | "
            f"passive_NoGo={res_c['passive_full_contrast_nogo_mean']} | "
            f"dale_viol={res_c['dale_violations_mean']}",
            flush=True,
        )

    print(
        "\n=== EXPERIMENT 1B: LIVE 26-DOF MUJOCO 2AFC + SPIKING LIF CROSS-CHECK ===",
        flush=True,
    )
    # Train a fresh seed=7 brain with identical dt_sec=0.004 for live MuJoCo 2AFC verification
    emb_brain = MouseWholeBrainSimulator(
        conn_intact, plasticity=base_cfg, dt_sec=0.004, seed=7, noise_std=0.06
    )
    _train_2afc_brain(emb_brain, n_trials=220, seed=7, apply_plasticity=True)
    embodied_2afc = _run_embodied_mujoco_2afc_verification(emb_brain, conn_intact)
    for k, v in embodied_2afc.items():
        print(f"  {k}: {v}", flush=True)

    print(
        "\n=== EXPERIMENT 2A: MARKOWITZ (2023) LIVE 3D MUJOCO CLOSED-LOOP OPTO-DA ===",
        flush=True,
    )
    mk_cl = _run_markowitz_closed_loop_suite(
        conn_intact, bench["markowitz_2023"], use_mujoco_all=not bool(args.no_mujoco)
    )
    for cname, v in mk_cl["conditions"].items():
        print(
            f"  {cname:20s}: fc={v['mean_fold_change']} | corr={v['timecourse_corr_vs_markowitz']} | fid={v['mujoco_3d_fidelity']} | dale_v={v['dale_violations_max']}",
            flush=True,
        )

    print(
        "\n=== EXPERIMENT 2B: MARKOWITZ (2023) SPONTANEOUS DA CAUSAL LAG KERNEL ===",
        flush=True,
    )
    mk_sp = _run_markowitz_spontaneous_lag_suite(conn_intact, bench["markowitz_2023"])
    for k in (
        "sim_dynamic_dale",
        "sim_static_no_plasticity",
        "sim_d1_only",
        "sim_free_sign",
        "sim_dynamic_live_mujoco_3d",
    ):
        v = mk_sp[k]
        print(
            f"  {k:28s}: lag0={v['lag_0']:+.3f} lag+1={v['lag_plus1']:+.3f} lag+2={v['lag_plus2']:+.3f} lag-1={v['lag_minus1']:+.3f} | asym={v['causal_asymmetry_future_minus_past']:+.3f} | corr={v['corr_vs_emp_dynamic']} | dale_v={v['dale_violations_max']}",
            flush=True,
        )

    payload = {
        "study": "Plasticity After Sign",
        "provenance": {
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "dt_sec": 0.004,
            "use_mujoco_exp2a": not bool(args.no_mujoco),
            "numpy_version": np.__version__,
        },
        "experiment_1_zatka_haas_2021": zh_results,
        "experiment_1b_embodied_mujoco_and_lif": embodied_2afc,
        "experiment_2a_markowitz_closed_loop": mk_cl,
        "experiment_2b_markowitz_spontaneous_lags": mk_sp,
    }
    atomic_write_json(out_json, payload)
    print(f"\nSaved complete study results to {out_json}")


if __name__ == "__main__":
    main()
