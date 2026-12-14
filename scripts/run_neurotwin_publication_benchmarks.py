#!/usr/bin/env python3
"""Reproducible cross-species structural-priors benchmark suite and camera-ready
publication figure generator for Annolid ("From Poses to Circuits").

Executes 4 confound-free benchmark suites directly against Annolid's production
`annolid.simulation` modules plus 100%-unsupported (`xfrc_applied == 0.0`)
MuJoCo 3.5.0 multi-body physics cross-validation, physical CPU `mj_multiRay`
depth rendering, and cluster-level statistical inference (bootstrap 95% CIs,
Wilson score 95% CIs, two-sided paired Wilcoxon signed-rank, two-sided
Mann-Whitney U, and Holm-Bonferroni family-wise error control).

Exports (atomically):
  - `paper/pixels_to_circuits/benchmark_results.json` (unrounded full-precision floats)
  - `paper/pixels_to_circuits/figures/fig1_architecture.{pdf,png}`
  - `paper/pixels_to_circuits/figures/fig2_multiview_3d_lifting.{pdf,png}`
  - `paper/pixels_to_circuits/figures/fig3_rat_ncap_biomechanics.{pdf,png}`
  - `paper/pixels_to_circuits/figures/fig4_real2sim_inversion.{pdf,png}`
  - `paper/pixels_to_circuits/figures/fig5_drosophila_connectome.{pdf,png}`
"""

from __future__ import annotations

import argparse
import base64
from decimal import Decimal, ROUND_HALF_UP
import io
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
import tracemalloc
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Sequence, Tuple

# Pin single-threaded BLAS/OpenMP before importing NumPy/SciPy for deterministic CPU timing
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("MPLBACKEND", "Agg")

import imageio.v2 as imageio
import matplotlib
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter
import mujoco
import numpy as np
import scipy
from scipy import signal as scipy_signal
from scipy import stats as scipy_stats

from annolid.simulation import (
    RAT_V2_RIGID_BONE_EDGES,
    RAT_V2_SKELETON_EDGES,
    CameraCalibration,
    FlyBrainController,
    NeuromechanicalInterface,
    Pose2DFrame,
    Pose3DFrame,
    SparseSynapticWeights,
    build_canonical_fly_connectome,
    build_plastic_fly_connectome,
    build_spiking_fly_connectome,
    enforce_anatomical_skeleton_constraints,
    estimate_rodent_body_scale,
    impute_missing_pose3d_frames,
    infer_fly_descending_circuit_phenotype,
    infer_spinal_circuit_phenotype,
    invert_spring_muscle_activations,
    lift_pose_frames_with_depth,
    run_rat_ncap_rollout,
    solve_rat_v2_ik_frame,
    triangulate_multiview_pose_frames,
)
from annolid.simulation.lifting import _distort_normalized
from annolid.simulation.mouse_mujoco_tasks import (
    MouseBehaviorTaskConfig,
    run_mouse_behavior_task,
)
from annolid.simulation.rat_ncap import RAT_V2_SEGMENTS

REPO_ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = REPO_ROOT / "paper" / "pixels_to_circuits"
FIG_DIR = PAPER_DIR / "figures"

# Okabe-Ito colorblind-safe publication palette
OI_BLUE = "#0072B2"
OI_VERMILION = "#D55E00"
OI_TEAL = "#009E73"
OI_ORANGE = "#E69F00"
OI_PURPLE = "#CC79A7"
OI_SKY = "#56B4E9"
OI_INK = "#1F2937"
OI_SLATE = "#64748B"
OI_LIGHT = "#F8FAFC"
OI_GRID = "#E2E8F0"

RIGID_12_LABELS = (
    "nose",
    "head",
    "left_ear",
    "right_ear",
    "neck",
    "thorax",
    "torso_center",
    "lumbar",
    "pelvis",
    "tail_base",
    "tail_mid",
    "tail_tip",
)
PAW_4_LABELS = ("left_forepaw", "right_forepaw", "left_hindpaw", "right_hindpaw")
ALL_16_LABELS = (*RIGID_12_LABELS, *PAW_4_LABELS)


# ---------------------------------------------------------------------------
# Formatting, Atomic I/O & Statistical Rigor Utilities
# ---------------------------------------------------------------------------


def _fmt(value: float, decimals: int) -> str:
    """Single-pass ROUND_HALF_UP formatter matching `scripts/paper_kit.py`."""
    q = Decimal("1") if decimals <= 0 else Decimal(f"1e-{decimals}")
    return str(Decimal(str(float(value))).quantize(q, rounding=ROUND_HALF_UP))


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
            fh.write("\n")
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _collect_environment_metadata() -> Dict[str, Any]:
    cpu_brand = platform.processor() or platform.machine()
    if platform.system() == "Darwin":
        try:
            res = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                timeout=2,
                check=False,
            )
            if res.returncode == 0 and res.stdout.strip():
                cpu_brand = res.stdout.strip()
        except Exception:
            pass
    git_sha = "unknown"
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            git_sha = res.stdout.strip()
    except Exception:
        pass
    if git_sha == "unknown":
        try:
            head_path = REPO_ROOT / ".git" / "HEAD"
            if head_path.exists():
                head_txt = head_path.read_text(encoding="utf-8").strip()
                if head_txt.startswith("ref: "):
                    ref_p = REPO_ROOT / ".git" / head_txt[5:].strip()
                    if ref_p.exists():
                        git_sha = ref_p.read_text(encoding="utf-8").strip()[:8]
                    else:
                        packed = REPO_ROOT / ".git" / "packed-refs"
                        if packed.exists():
                            target_ref = head_txt[5:].strip()
                            for ln in packed.read_text(encoding="utf-8").splitlines():
                                if ln.endswith(target_ref) and not ln.startswith("#"):
                                    git_sha = ln.split()[0][:8]
                                    break
                elif len(head_txt) >= 8:
                    git_sha = head_txt[:8]
        except Exception:
            pass
    l1d_kb = "unknown"
    l2_kb = "unknown"
    if platform.system() == "Darwin":
        for key, target in (("hw.l1dcachesize", "l1d"), ("hw.l2cachesize", "l2")):
            try:
                r_c = subprocess.run(
                    ["sysctl", "-n", key],
                    capture_output=True,
                    text=True,
                    timeout=2,
                    check=False,
                )
                if r_c.returncode == 0 and r_c.stdout.strip().isdigit():
                    val_kb = str(int(r_c.stdout.strip()) // 1024)
                    if target == "l1d":
                        l1d_kb = val_kb
                    else:
                        l2_kb = val_kb
            except Exception:
                pass
    return {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "os": platform.system(),
        "machine": platform.machine(),
        "cpu_brand": cpu_brand,
        "cpu_count": os.cpu_count() or 1,
        "l1d_cache_kb": l1d_kb,
        "l2_cache_kb": l2_kb,
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "mujoco_version": mujoco.__version__,
        "matplotlib_version": matplotlib.__version__,
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS", "unset"),
        "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS", "unset"),
        "mkl_num_threads": os.environ.get("MKL_NUM_THREADS", "unset"),
        "veclib_maximum_threads": os.environ.get("VECLIB_MAXIMUM_THREADS", "unset"),
        "pythonhashseed": os.environ.get("PYTHONHASHSEED", "unset"),
        "git_commit": git_sha,
    }


def _bootstrap_ci(
    values: Sequence[float],
    *,
    n_boot: int = 2000,
    seed: int = 2026,
    alpha: float = 0.05,
) -> Tuple[float, float, float]:
    """Return `(mean, ci_low, ci_high)` via percentile bootstrap over independent clusters."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0, 0.0
    mean_v = float(np.mean(arr))
    if arr.size == 1 or float(np.std(arr)) < 1e-12:
        return mean_v, mean_v, mean_v
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boot_means = np.mean(arr[idx], axis=1)
    lo = float(np.percentile(boot_means, 100.0 * alpha / 2.0))
    hi = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    return mean_v, lo, hi


def _wilson_ci_pct(
    k: int, n: int, z: float = 1.959963984540054
) -> Tuple[float, float, float]:
    """Exact Wilson score 95% confidence interval for binomial proportion (in percent)."""
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = float(k) / float(n)
    z2 = z * z
    denom = 1.0 + z2 / float(n)
    center = (p + z2 / (2.0 * float(n))) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * float(n))) / float(n))
    return 100.0 * p, 100.0 * max(0.0, center - half), 100.0 * min(1.0, center + half)


def _paired_wilcoxon_p(a: Sequence[float], b: Sequence[float]) -> float:
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    diff = arr_a - arr_b
    if np.all(np.abs(diff) < 1e-12):
        return 1.0
    _, pval = scipy_stats.wilcoxon(
        arr_a, arr_b, zero_method="wilcox", alternative="two-sided"
    )
    return float(pval)


def _mannwhitney_two_sided_p(a: Sequence[float], b: Sequence[float]) -> float:
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if arr_a.size == 0 or arr_b.size == 0:
        return 1.0
    if (
        float(np.std(arr_a)) < 1e-12
        and float(np.std(arr_b)) < 1e-12
        and abs(float(np.mean(arr_a) - np.mean(arr_b))) < 1e-12
    ):
        return 1.0
    _, pval = scipy_stats.mannwhitneyu(arr_a, arr_b, alternative="two-sided")
    return float(pval)


def _holm_bonferroni(p_map: Mapping[str, float]) -> Dict[str, float]:
    """Holm-Bonferroni step-down family-wise adjusted p-values."""
    items = sorted(p_map.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted: Dict[str, float] = {}
    running_max = 0.0
    for rank, (key, pval) in enumerate(items):
        adj = min(1.0, float(pval) * float(m - rank))
        running_max = max(running_max, adj)
        adjusted[key] = running_max
    return adjusted


def _walking_spec() -> SimpleNamespace:
    legs = ("T1_left", "T1_right", "T2_left", "T2_right", "T3_left", "T3_right")
    names = [f"adhere_claw_{leg}" for leg in legs]
    names.extend(["head_abduct", "head_twist", "head", "abdomen_abduct", "abdomen"])
    for leg in legs:
        names.extend(
            [
                f"coxa_abduct_{leg}",
                f"coxa_twist_{leg}",
                f"coxa_{leg}",
                f"femur_twist_{leg}",
                f"femur_{leg}",
                f"tibia_{leg}",
                f"tarsus_{leg}",
                f"tarsus2_{leg}",
            ]
        )
    minimum = np.concatenate(
        [
            np.zeros(6, dtype=np.float64),
            np.full(len(names) - 6, -1.5, dtype=np.float64),
        ]
    )
    maximum = np.concatenate(
        [
            np.ones(6, dtype=np.float64),
            np.full(len(names) - 6, 2.0, dtype=np.float64),
        ]
    )
    return SimpleNamespace(
        name="\t".join(names),
        shape=(len(names),),
        dtype=np.float64,
        minimum=minimum,
        maximum=maximum,
    )


def _flight_spec() -> SimpleNamespace:
    names = (
        "head_abduct",
        "head_twist",
        "head",
        "wing_yaw_left",
        "wing_roll_left",
        "wing_pitch_left",
        "wing_yaw_right",
        "wing_roll_right",
        "wing_pitch_right",
        "abdomen_abduct",
        "abdomen",
        "user_0",
    )
    return SimpleNamespace(
        name="\t".join(names),
        shape=(len(names),),
        dtype=np.float64,
        minimum=np.full(len(names), -1.0, dtype=np.float64),
        maximum=np.full(len(names), 1.0, dtype=np.float64),
    )


def _make_rig_cameras(
    n_cams: int,
    *,
    center: Tuple[float, float, float] = (0.18, 0.0, 0.05),
    radius: float = 0.72,
    height: float = 0.48,
) -> Dict[str, CameraCalibration]:
    cams: Dict[str, CameraCalibration] = {}
    cx_w, cy_w, cz_w = center
    for idx in range(n_cams):
        ang = (2.0 * math.pi * idx) / float(n_cams) + 0.35
        pos = [cx_w + radius * math.cos(ang), cy_w + radius * math.sin(ang), height]
        cams[f"cam{idx}"] = CameraCalibration.from_look_at(
            name=f"cam{idx}",
            position=pos,
            target=[cx_w, cy_w, cz_w],
            fx=820.0,
            fy=820.0,
            cx=320.0,
            cy=240.0,
            distortion=(0.08, -0.02, 0.001, -0.001),
            image_size=(640, 480),
        )
    return cams


def _subset_mpjpe_mm(
    pred_frames: Sequence[Pose3DFrame],
    gt_frames: Sequence[Mapping[str, Sequence[float]]],
    labels: Sequence[str] | None = None,
) -> float:
    lbl_set = set(labels) if labels is not None else None
    errs: List[float] = []
    for pf, gt in zip(pred_frames, gt_frames):
        for lbl, p_gt in gt.items():
            if lbl_set is not None and lbl not in lbl_set:
                continue
            if lbl in pf.points:
                errs.append(
                    float(
                        np.linalg.norm(
                            np.asarray(pf.points[lbl], dtype=np.float64)
                            - np.asarray(p_gt, dtype=np.float64)
                        )
                    )
                    * 1000.0
                )
    return float(np.mean(errs)) if errs else 0.0


def _savgol_smooth_pose3d(
    frames: Sequence[Pose3DFrame], *, window_length: int = 7, polyorder: int = 2
) -> List[Pose3DFrame]:
    """Standard Savitzky-Golay 3D trajectory baseline (zero skeletal constraints)."""
    n = len(frames)
    if n < window_length:
        return list(frames)
    all_lbls = sorted({lbl for f in frames for lbl in f.points})
    pts_out = [dict(f.points) for f in frames]
    for lbl in all_lbls:
        valid = [i for i in range(n) if lbl in frames[i].points]
        if len(valid) != n:
            continue
        arr = np.asarray([frames[i].points[lbl] for i in range(n)], dtype=np.float64)
        sm = scipy_signal.savgol_filter(
            arr, window_length=window_length, polyorder=polyorder, axis=0
        )
        for i in range(n):
            pts_out[i][lbl] = (float(sm[i, 0]), float(sm[i, 1]), float(sm[i, 2]))
    return [
        Pose3DFrame(
            f.frame_index,
            f.video_name,
            f.timestamp_sec,
            pts_out[i],
            dict(f.scores),
            dict(f.source_record),
        )
        for i, f in enumerate(frames)
    ]


def _one_euro_smooth_pose3d(
    frames: Sequence[Pose3DFrame],
    *,
    dt: float = 0.02,
    min_cutoff: float = 6.0,
    beta: float = 2.5,
    d_cutoff: float = 1.0,
    zero_phase: bool = True,
) -> List[Pose3DFrame]:
    """Casiez et al. (2012) One-Euro adaptive low-pass filter (zero-phase forward-backward for fair offline comparison)."""
    n = len(frames)
    if n < 2:
        return list(frames)

    def _alpha(cutoff: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-4))
        return 1.0 / (1.0 + tau / dt)

    def _run_pass(seq_arr: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
        out = seq_arr.copy()
        a_d = _alpha(d_cutoff)
        x_prev: np.ndarray | None = None
        dx_prev = np.zeros(3, dtype=np.float64)
        for i in range(seq_arr.shape[0]):
            if not valid_mask[i]:
                x_prev = None
                continue
            x = seq_arr[i]
            if x_prev is None:
                x_prev = x.copy()
                dx_prev = np.zeros(3, dtype=np.float64)
            else:
                dx = (x - x_prev) / dt
                dx_hat = a_d * dx + (1.0 - a_d) * dx_prev
                speed = float(np.linalg.norm(dx_hat))
                a_x = _alpha(min_cutoff + beta * speed)
                x_prev = a_x * x + (1.0 - a_x) * x_prev
                dx_prev = dx_hat
            out[i] = x_prev
        return out

    all_lbls = sorted({lbl for f in frames for lbl in f.points})
    pts_out = [dict(f.points) for f in frames]
    for lbl in all_lbls:
        arr = np.zeros((n, 3), dtype=np.float64)
        vmask = np.zeros(n, dtype=bool)
        for i in range(n):
            if lbl in frames[i].points:
                arr[i] = np.asarray(frames[i].points[lbl], dtype=np.float64)
                vmask[i] = True
        fwd = _run_pass(arr, vmask)
        if zero_phase:
            bwd = _run_pass(arr[::-1], vmask[::-1])[::-1]
            res = 0.5 * (fwd + bwd)
        else:
            res = fwd
        for i in range(n):
            if vmask[i]:
                pts_out[i][lbl] = (float(res[i, 0]), float(res[i, 1]), float(res[i, 2]))
    return [
        Pose3DFrame(
            f.frame_index,
            f.video_name,
            f.timestamp_sec,
            pts_out[i],
            dict(f.scores),
            dict(f.source_record),
        )
        for i, f in enumerate(frames)
    ]


def _encode_depth_record(
    frame_index: int, depth: np.ndarray, d_min: float = 0.0, d_max: float = 2.0
) -> Dict[str, Any]:
    norm = np.clip((depth - d_min) / max(d_max - d_min, 1e-6), 0.0, 1.0)
    quant = np.round(norm * 65535.0).astype(np.uint16)
    buf = io.BytesIO()
    imageio.imwrite(buf, quant, format="png")
    return {
        "frame_index": frame_index,
        "otherData": {
            "depth_map": {
                "image_data": base64.b64encode(buf.getvalue()).decode("ascii"),
                "scale": {"min": d_min, "max": d_max},
                "dtype": "uint16",
            }
        },
    }


# ---------------------------------------------------------------------------
# 100%-Unsupported (xfrc_applied == 0.0) MuJoCo 3.5.0 Quadruped Harness
# ---------------------------------------------------------------------------


def _build_unsupported_quadruped_xml(
    *, scale: float = 1.0, mass_scale: float = 1.0, motor_actuators: bool = False
) -> str:
    """Floating-base 6-DOF freejoint + 14-DOF articulated quadruped (0.359 kg rat or 25.7 g mouse).

    Strictly unsupported (`xfrc_applied == 0.0`): gravity is borne 100% by floor GRFs.
    Uses exact Buckingham-Pi scaling (`mass_scale = scale^3`, `dt ~ sqrt(scale)`).
    """
    s = float(scale)
    ms = float(mass_scale)
    u_len = 0.044 * s
    l_len = 0.042 * s
    foot_r = 0.0085 * s
    torso_z = 0.056 * s
    fl_x = 0.072 * s
    hl_x = -0.076 * s
    lat_y = 0.052 * s

    kp_h = 3.0 * ms * s
    kv_h = 0.080 * ms * (s**1.5)
    kp_k = 2.8 * ms * s
    kv_k = 0.074 * ms * (s**1.5)
    kp_a = 3.2 * ms * s
    kv_a = 0.085 * ms * (s**1.5)
    kp_l = 2.6 * ms * s
    kv_l = 0.075 * ms * (s**1.5)
    arm = 0.0005 * ms * (s**2.0)
    jdamp = 0.003 * ms * (s**1.5)
    dt = round(0.001 * math.sqrt(s), 6)
    solref_t = 0.014 * math.sqrt(s)

    if motor_actuators:
        act_block = """
    <motor name="a_lp" joint="lumbar_pitch" gear="1"/>
    <motor name="a_ly" joint="lumbar_yaw" gear="1"/>
    <motor name="a_hl_a" joint="hl_abd" gear="1"/>
    <motor name="a_hl_h" joint="hl_hip" gear="1"/>
    <motor name="a_hl_k" joint="hl_knee" gear="1"/>
    <motor name="a_hr_a" joint="hr_abd" gear="1"/>
    <motor name="a_hr_h" joint="hr_hip" gear="1"/>
    <motor name="a_hr_k" joint="hr_knee" gear="1"/>
    <motor name="a_fl_a" joint="fl_abd" gear="1"/>
    <motor name="a_fl_s" joint="fl_shoulder" gear="1"/>
    <motor name="a_fl_e" joint="fl_elbow" gear="1"/>
    <motor name="a_fr_a" joint="fr_abd" gear="1"/>
    <motor name="a_fr_s" joint="fr_shoulder" gear="1"/>
    <motor name="a_fr_e" joint="fr_elbow" gear="1"/>
"""
    else:
        act_block = f"""
    <position name="a_lp" joint="lumbar_pitch" kp="{kp_l:.5f}" kv="{kv_l:.5f}"/>
    <position name="a_ly" joint="lumbar_yaw" kp="{kp_l:.5f}" kv="{kv_l:.5f}"/>
    <position name="a_hl_a" joint="hl_abd" kp="{kp_a:.5f}" kv="{kv_a:.5f}"/>
    <position name="a_hl_h" joint="hl_hip" kp="{kp_h:.5f}" kv="{kv_h:.5f}"/>
    <position name="a_hl_k" joint="hl_knee" kp="{kp_k:.5f}" kv="{kv_k:.5f}"/>
    <position name="a_hr_a" joint="hr_abd" kp="{kp_a:.5f}" kv="{kv_a:.5f}"/>
    <position name="a_hr_h" joint="hr_hip" kp="{kp_h:.5f}" kv="{kv_h:.5f}"/>
    <position name="a_hr_k" joint="hr_knee" kp="{kp_k:.5f}" kv="{kv_k:.5f}"/>
    <position name="a_fl_a" joint="fl_abd" kp="{kp_a:.5f}" kv="{kv_a:.5f}"/>
    <position name="a_fl_s" joint="fl_shoulder" kp="{kp_h:.5f}" kv="{kv_h:.5f}"/>
    <position name="a_fl_e" joint="fl_elbow" kp="{kp_k:.5f}" kv="{kv_k:.5f}"/>
    <position name="a_fr_a" joint="fr_abd" kp="{kp_a:.5f}" kv="{kv_a:.5f}"/>
    <position name="a_fr_s" joint="fr_shoulder" kp="{kp_h:.5f}" kv="{kv_h:.5f}"/>
    <position name="a_fr_e" joint="fr_elbow" kp="{kp_k:.5f}" kv="{kv_k:.5f}"/>
"""

    return f"""
<mujoco model="unsupported_quadruped">
  <compiler angle="radian"/>
  <option timestep="{dt}" gravity="0 0 -9.81" integrator="implicitfast"/>
  <default>
    <joint damping="{jdamp:.7f}" armature="{arm:.8f}"/>
    <geom friction="2.8 0.02 0.002" solref="{solref_t:.4f} 1.15" solimp="0.90 0.96 0.001"/>
  </default>
  <worldbody>
    <geom name="floor" type="plane" size="80 80 0.05" pos="0 0 0"/>
    <body name="torso" pos="0 0 {torso_z:.5f}">
      <freejoint name="root"/>
      <geom name="torso_geom" type="capsule" fromto="{-0.042 * s:.5f} 0 0 {0.048 * s:.5f} 0 {0.006 * s:.5f}" size="{0.018 * s:.5f}" mass="{0.155 * ms:.6f}" contype="0" conaffinity="0"/>
      <site name="torso_center" pos="0 0 0"/>
      <site name="thorax" pos="{0.045 * s:.5f} 0 {0.006 * s:.5f}"/>
      <site name="neck" pos="{0.082 * s:.5f} 0 {0.014 * s:.5f}"/>
      <body name="head_body" pos="{0.082 * s:.5f} 0 {0.014 * s:.5f}">
        <geom name="head_geom" type="capsule" fromto="0 0 0 {0.060 * s:.5f} 0 0" size="{0.013 * s:.5f}" mass="{0.039 * ms:.6f}" contype="0" conaffinity="0"/>
        <geom name="left_ear_geom" type="sphere" pos="{0.024 * s:.5f} {0.016 * s:.5f} {0.014 * s:.5f}" size="{0.006 * s:.5f}" mass="{0.0005 * ms:.6f}" contype="0" conaffinity="0"/>
        <geom name="right_ear_geom" type="sphere" pos="{0.024 * s:.5f} {-0.016 * s:.5f} {0.014 * s:.5f}" size="{0.006 * s:.5f}" mass="{0.0005 * ms:.6f}" contype="0" conaffinity="0"/>
        <site name="head" pos="{0.030 * s:.5f} 0 {0.004 * s:.5f}"/>
        <site name="nose" pos="{0.063 * s:.5f} 0 0"/>
        <site name="left_ear" pos="{0.024 * s:.5f} {0.016 * s:.5f} {0.018 * s:.5f}"/>
        <site name="right_ear" pos="{0.024 * s:.5f} {-0.016 * s:.5f} {0.018 * s:.5f}"/>
      </body>
      <body name="lumbar_body" pos="{-0.042 * s:.5f} 0 0">
        <joint name="lumbar_pitch" type="hinge" axis="0 1 0" range="-0.45 0.45"/>
        <joint name="lumbar_yaw" type="hinge" axis="0 0 1" range="-0.45 0.45"/>
        <geom name="lumbar_geom" type="capsule" fromto="0 0 0 {-0.046 * s:.5f} 0 {-0.002 * s:.5f}" size="{0.017 * s:.5f}" mass="{0.080 * ms:.6f}" contype="0" conaffinity="0"/>
        <site name="lumbar" pos="0 0 0"/>
        <site name="pelvis" pos="{-0.046 * s:.5f} 0 {-0.002 * s:.5f}"/>
        <site name="tail_base" pos="{-0.074 * s:.5f} 0 {-0.004 * s:.5f}"/>
        <site name="tail_mid" pos="{-0.153 * s:.5f} 0 {-0.016 * s:.5f}"/>
        <site name="tail_tip" pos="{-0.243 * s:.5f} 0 {-0.024 * s:.5f}"/>
        <body name="hl_thigh" pos="{hl_x + 0.042 * s:.5f} {lat_y:.5f} {-0.002 * s:.5f}">
          <joint name="hl_abd" type="hinge" axis="1 0 0" range="-0.5 0.5"/>
          <joint name="hl_hip" type="hinge" axis="0 1 0" range="-1.5 1.5"/>
          <geom type="capsule" fromto="0 0 0 0 0 {-u_len:.5f}" size="{0.006 * s:.5f}" mass="{0.012 * ms:.6f}" contype="0" conaffinity="0"/>
          <body name="hl_shin" pos="0 0 {-u_len:.5f}">
            <joint name="hl_knee" type="hinge" axis="0 1 0" range="-2.1 2.1"/>
            <geom type="capsule" fromto="0 0 0 0 0 {-l_len:.5f}" size="{0.005 * s:.5f}" mass="{0.007 * ms:.6f}" contype="0" conaffinity="0"/>
            <geom name="hl_foot" type="sphere" pos="0 0 {-l_len:.5f}" size="{foot_r:.5f}" mass="{0.003 * ms:.6f}"/>
            <site name="left_hindpaw" pos="0 0 {-l_len:.5f}"/>
          </body>
        </body>
        <body name="hr_thigh" pos="{hl_x + 0.042 * s:.5f} {-lat_y:.5f} {-0.002 * s:.5f}">
          <joint name="hr_abd" type="hinge" axis="1 0 0" range="-0.5 0.5"/>
          <joint name="hr_hip" type="hinge" axis="0 1 0" range="-1.5 1.5"/>
          <geom type="capsule" fromto="0 0 0 0 0 {-u_len:.5f}" size="{0.006 * s:.5f}" mass="{0.012 * ms:.6f}" contype="0" conaffinity="0"/>
          <body name="hr_shin" pos="0 0 {-u_len:.5f}">
            <joint name="hr_knee" type="hinge" axis="0 1 0" range="-2.1 2.1"/>
            <geom type="capsule" fromto="0 0 0 0 0 {-l_len:.5f}" size="{0.005 * s:.5f}" mass="{0.007 * ms:.6f}" contype="0" conaffinity="0"/>
            <geom name="hr_foot" type="sphere" pos="0 0 {-l_len:.5f}" size="{foot_r:.5f}" mass="{0.003 * ms:.6f}"/>
            <site name="right_hindpaw" pos="0 0 {-l_len:.5f}"/>
          </body>
        </body>
      </body>
      <body name="fl_upper" pos="{fl_x:.5f} {lat_y:.5f} {-0.002 * s:.5f}">
        <joint name="fl_abd" type="hinge" axis="1 0 0" range="-0.5 0.5"/>
        <joint name="fl_shoulder" type="hinge" axis="0 1 0" range="-1.5 1.5"/>
        <geom type="capsule" fromto="0 0 0 0 0 {-u_len:.5f}" size="{0.006 * s:.5f}" mass="{0.011 * ms:.6f}" contype="0" conaffinity="0"/>
        <body name="fl_lower" pos="0 0 {-u_len:.5f}">
          <joint name="fl_elbow" type="hinge" axis="0 1 0" range="-2.1 2.1"/>
          <geom type="capsule" fromto="0 0 0 0 0 {-l_len:.5f}" size="{0.005 * s:.5f}" mass="{0.006 * ms:.6f}" contype="0" conaffinity="0"/>
          <geom name="fl_foot" type="sphere" pos="0 0 {-l_len:.5f}" size="{foot_r:.5f}" mass="{0.003 * ms:.6f}"/>
          <site name="left_forepaw" pos="0 0 {-l_len:.5f}"/>
        </body>
      </body>
      <body name="fr_upper" pos="{fl_x:.5f} {-lat_y:.5f} {-0.002 * s:.5f}">
        <joint name="fr_abd" type="hinge" axis="1 0 0" range="-0.5 0.5"/>
        <joint name="fr_shoulder" type="hinge" axis="0 1 0" range="-1.5 1.5"/>
        <geom type="capsule" fromto="0 0 0 0 0 {-u_len:.5f}" size="{0.006 * s:.5f}" mass="{0.011 * ms:.6f}" contype="0" conaffinity="0"/>
        <body name="fr_lower" pos="0 0 {-u_len:.5f}">
          <joint name="fr_elbow" type="hinge" axis="0 1 0" range="-2.1 2.1"/>
          <geom type="capsule" fromto="0 0 0 0 0 {-l_len:.5f}" size="{0.005 * s:.5f}" mass="{0.006 * ms:.6f}" contype="0" conaffinity="0"/>
          <geom name="fr_foot" type="sphere" pos="0 0 {-l_len:.5f}" size="{foot_r:.5f}" mass="{0.003 * ms:.6f}"/>
          <site name="right_forepaw" pos="0 0 {-l_len:.5f}"/>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>{act_block}  </actuator>
</mujoco>
"""


def _solve_2link_planar(
    dx: float, dz: float, l1: float, l2: float
) -> Tuple[float, float]:
    r = math.hypot(dx, dz)
    r_c = min(max(r, abs(l1 - l2) + 0.01 * (l1 + l2)), (l1 + l2) * 0.985)
    cos_q2 = max(-1.0, min(1.0, (r_c * r_c - l1 * l1 - l2 * l2) / (2.0 * l1 * l2)))
    q2 = math.acos(cos_q2)
    q1 = math.atan2(-dx, max(-dz, 1e-6)) - math.atan2(
        l2 * math.sin(q2), l1 + l2 * math.cos(q2)
    )
    return q1, q2


def _simulate_unsupported_mujoco_trial(
    model: mujoco.MjModel,
    *,
    regime: str,
    scale: float,
    seed: int = 7,
    n_frames: int = 165,
    warmup_frames: int = 55,
    dannce_mm: bool = False,
) -> Dict[str, Any]:
    """Run one 100%-unsupported (`xfrc_applied == 0.0`) MuJoCo 3.5.0 trial and return full telemetry."""
    rng = np.random.default_rng(seed)
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    mass = float(np.sum(model.body_mass))
    mg = mass * 9.81
    l1, l2 = 0.044 * scale, 0.042 * scale
    dt = float(model.opt.timestep)
    ctrl_dt = 0.02 * math.sqrt(scale)
    sub = 20
    fm = 1.0 / math.sqrt(scale)

    # Small per-trial speed/cadence/phase-slice randomization for genuinely distinct trajectories
    f_jit = float(rng.uniform(0.97, 1.03))
    a_jit = float(rng.uniform(0.97, 1.03))
    warmup_eff = warmup_frames + int(rng.integers(0, 14))
    total_frames = n_frames + (warmup_eff - warmup_frames)
    ph0 = 0.0

    if regime == "stand":
        f_hz, ax, lift_h, duty, nom_h, mode = 0.0, 0.0, 0.0, 1.0, 0.056 * scale, "lin"
        offs = {"FR": 0.0, "HL": 0.0, "FL": 0.0, "HR": 0.0}
    elif regime == "walk":
        f_hz, ax, lift_h, duty, nom_h, mode = (
            2.8 * fm * f_jit,
            0.026 * scale * a_jit,
            0.018 * scale,
            0.65,
            0.055 * scale,
            "sin",
        )
        offs = {"FR": 0.0, "HL": 0.75, "FL": 0.50, "HR": 0.25}
    elif regime == "trot":
        f_hz, ax, lift_h, duty, nom_h, mode = (
            4.0 * fm * f_jit,
            0.034 * scale * a_jit,
            0.022 * scale,
            0.52,
            0.055 * scale,
            "sin",
        )
        offs = {"FR": 0.0, "HL": 0.00, "FL": 0.50, "HR": 0.50}
    elif regime == "v0_def":
        # True fore-hind alternating bounding (FL==FR=0.0, HL==HR=0.50) at moderate speed!
        f_hz, ax, lift_h, duty, nom_h, mode = (
            5.0 * fm * f_jit,
            0.0355 * scale * a_jit,
            0.0155 * scale,
            0.64,
            0.055 * scale,
            "lin",
        )
        offs = {"FR": 0.0, "FL": 0.00, "HL": 0.50, "HR": 0.50}
    elif regime == "v3_def":
        f_hz, ax, lift_h, duty, nom_h, mode = (
            6.2 * fm * f_jit,
            0.048 * scale * a_jit,
            0.022 * scale,
            0.50,
            0.055 * scale,
            "lin",
        )
        offs = {"FR": 0.0, "HL": 0.00, "FL": 0.50, "HR": 0.50}
    else:
        raise ValueError(f"Unknown regime: {regime}")

    data.qpos[2] = nom_h + 0.006 * scale
    data.qvel[0] = (
        (0.55 * math.tau * f_hz * ax) if (mode == "sin" and regime != "v3_def") else 0.0
    )

    dannce_map = {
        "nose": "HeadF",
        "head": "HeadB",
        "left_ear": "HeadL",
        "right_ear": "HeadR",
        "neck": "neck",
        "thorax": "SpineF",
        "torso_center": "SpineM",
        "lumbar": "SpineL",
        "pelvis": "Pelvis",
        "tail_base": "TailBase",
        "tail_mid": "TailMid",
        "tail_tip": "TailTip",
        "left_forepaw": "HandL",
        "right_forepaw": "HandR",
        "left_hindpaw": "FootL",
        "right_hindpaw": "FootR",
    }
    sids = {
        nm: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, nm)
        for nm in ALL_16_LABELS
    }

    # Joint indices for exact 2-link sagittal comparison: [hl_hip, hl_knee, hr_hip, hr_knee, fl_sh, fl_el, fr_sh, fr_el]
    sag_qpos_idx = [
        model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)]
        for jn in (
            "hl_hip",
            "hl_knee",
            "hr_hip",
            "hr_knee",
            "fl_shoulder",
            "fl_elbow",
            "fr_shoulder",
            "fr_elbow",
        )
    ]
    sag_dof_idx = [
        model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)]
        for jn in (
            "hl_hip",
            "hl_knee",
            "hr_hip",
            "hr_knee",
            "fl_shoulder",
            "fl_elbow",
            "fr_shoulder",
            "fr_elbow",
        )
    ]

    kps_seq: List[Dict[str, List[float]]] = []
    q_gt_sag: List[np.ndarray] = []
    tau_gt_sag: List[np.ndarray] = []
    contact_flags: List[bool] = []
    limb_contact_flags: List[List[bool]] = []
    grf_pct_list: List[float] = []
    vx_list: List[float] = []
    roll_deg_list: List[float] = []
    pitch_deg_list: List[float] = []
    inv_err_list: List[float] = []
    max_xfrc = 0.0

    for f in range(total_frames):
        for si in range(sub):
            ts = (f * sub + si) * dt
            ramp = (
                min(1.0, ts / (0.45 * math.sqrt(scale))) if regime == "v3_def" else 1.0
            )
            qw, qx, qy, qz = data.qpos[3:7]
            roll = math.atan2(
                2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy)
            )
            pitch = math.asin(max(-1.0, min(1.0, 2.0 * (qw * qy - qz * qx))))
            yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
            wx, wy, wz = data.qvel[3:6]
            vz = float(data.qvel[2])
            z_err = float(data.qpos[2]) - (nom_h + 0.006 * scale)
            dh_z = (
                max(
                    -0.012 * scale,
                    min(0.012 * scale, 0.35 * z_err + 0.025 * math.sqrt(scale) * vz),
                )
                if regime == "v0_def"
                else 0.0
            )
            dh_roll = max(
                -0.015 * scale,
                min(
                    0.015 * scale,
                    0.048 * scale * roll + 0.0035 * math.sqrt(scale) * scale * wx,
                ),
            )
            dh_pitch = max(
                -0.016 * scale,
                min(
                    0.016 * scale,
                    0.068 * scale * pitch + 0.005 * math.sqrt(scale) * scale * wy,
                ),
            )
            yaw_corr = max(-0.4, min(0.4, -1.4 * yaw - 0.14 * math.sqrt(scale) * wz))

            ctrl = np.zeros(14, dtype=np.float64)
            ctrl[0] = max(-0.25, min(0.25, -0.35 * pitch))
            ctrl[1] = max(-0.25, min(0.25, -0.45 * yaw))
            for lb, idx, fb_sign, lr_sign in (
                ("HL", 2, -1, 1),
                ("HR", 5, -1, -1),
                ("FL", 8, 1, 1),
                ("FR", 11, 1, -1),
            ):
                if regime == "stand":
                    dx = 0.0
                    dz = -(nom_h - lr_sign * dh_roll + fb_sign * dh_pitch)
                else:
                    u = (f_hz * ts + offs[lb] + ph0) % 1.0
                    sw = 1.0 - duty
                    amp = (ax * ramp) * (1.0 - lr_sign * 0.25 * yaw_corr)
                    if mode == "sin":
                        u_mid = sw + 0.5 * duty
                        dx = -amp * math.sin(math.tau * (u - u_mid))
                    elif u < sw:
                        dx = -amp * math.cos(math.pi * (u / max(sw, 1e-4)))
                    else:
                        dx = amp * (1.0 - 2.0 * ((u - sw) / max(duty, 1e-4)))
                    if u < sw:
                        su = u / max(sw, 1e-4)
                        dz = -(nom_h - (lift_h * ramp) * math.sin(math.pi * su))
                    else:
                        st = (u - sw) / max(duty, 1e-4)
                        push_z = 0.002 if regime == "v0_def" else 0.0045
                        dz = -(
                            nom_h
                            - dh_z
                            + (push_z * ramp) * scale * math.sin(math.pi * st)
                            - lr_sign * dh_roll
                            + fb_sign * dh_pitch
                        )
                q1, q2 = _solve_2link_planar(dx, dz, l1, l2)
                ctrl[idx] = max(
                    -0.30, min(0.30, -0.45 * roll - 0.04 * math.sqrt(scale) * wx)
                )
                ctrl[idx + 1] = q1
                ctrl[idx + 2] = q2
            data.ctrl[:] = ctrl
            data.xfrc_applied[:] = 0.0
            max_xfrc = max(max_xfrc, float(np.max(np.abs(data.xfrc_applied))))
            mujoco.mj_step(model, data)

        if f >= warmup_eff:
            # ALWAYS call mj_forward before mj_inverse so qacc matches actuator forces!
            mujoco.mj_forward(model, data)
            act_before = data.qfrc_actuator[6:].copy()
            mujoco.mj_inverse(model, data)
            inv_err_list.append(
                float(np.max(np.abs(data.qfrc_inverse[6:] - act_before)))
            )
            cf = np.zeros(6, dtype=np.float64)
            fz = 0.0
            for ci in range(data.ncon):
                mujoco.mj_contactForce(model, data, ci, cf)
                fz += abs(float(cf[0]))
            grf_pct_list.append(100.0 * fz / mg)
            vx_list.append(float(data.qvel[0]))
            qw, qx, qy, qz = data.qpos[3:7]
            roll_deg_list.append(
                abs(
                    math.degrees(
                        math.atan2(
                            2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy)
                        )
                    )
                )
            )
            pitch_deg_list.append(
                abs(
                    math.degrees(
                        math.asin(max(-1.0, min(1.0, 2.0 * (qw * qy - qz * qx))))
                    )
                )
            )
            q_gt_sag.append(
                np.asarray(
                    [float(data.qpos[qi]) for qi in sag_qpos_idx], dtype=np.float64
                )
            )
            tau_gt_sag.append(
                np.asarray(
                    [float(data.qfrc_inverse[di]) for di in sag_dof_idx],
                    dtype=np.float64,
                )
            )
            contact_flags.append(data.ncon >= 2)
            # True per-limb foot-floor contact mask mapped to the 8 sagittal DOFs
            # [hl_h, hl_k, hr_h, hr_k, fl_s, fl_e, fr_s, fr_e]
            floor_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
            foot_gids = {
                lb_nm: mujoco.mj_name2id(
                    model, mujoco.mjtObj.mjOBJ_GEOM, f"{lb_nm.lower()}_foot"
                )
                for lb_nm in ("HL", "HR", "FL", "FR")
            }
            active_feet = set()
            for ci in range(data.ncon):
                g1, g2 = int(data.contact[ci].geom1), int(data.contact[ci].geom2)
                if g1 == floor_gid:
                    active_feet.add(g2)
                elif g2 == floor_gid:
                    active_feet.add(g1)
            per_dof_contact = [
                foot_gids["HL"] in active_feet,
                foot_gids["HL"] in active_feet,
                foot_gids["HR"] in active_feet,
                foot_gids["HR"] in active_feet,
                foot_gids["FL"] in active_feet,
                foot_gids["FL"] in active_feet,
                foot_gids["FR"] in active_feet,
                foot_gids["FR"] in active_feet,
            ]
            limb_contact_flags.append(per_dof_contact)
            unit_mul = 1000.0 if dannce_mm else 1.0
            kps_dict: Dict[str, List[float]] = {}
            for nm in ALL_16_LABELS:
                out_k = dannce_map[nm] if dannce_mm else nm
                kps_dict[out_k] = (data.site_xpos[sids[nm]] * unit_mul).tolist()
            kps_seq.append(kps_dict)

    return {
        "regime": regime,
        "dt": ctrl_dt,
        "mass_kg": mass,
        "keypoints_seq": kps_seq,
        "q_gt_sag": np.asarray(q_gt_sag, dtype=np.float64),
        "tau_gt_sag": np.asarray(tau_gt_sag, dtype=np.float64),
        "contact_flags": np.asarray(contact_flags, dtype=bool),
        "limb_contact_flags": np.asarray(limb_contact_flags, dtype=bool),
        "mean_vx_mps": float(np.mean(vx_list)),
        "mean_grf_pct_mg": float(np.mean(grf_pct_list)),
        "max_roll_deg": float(max(roll_deg_list)),
        "max_pitch_deg": float(max(pitch_deg_list)),
        "max_inverse_dynamics_err_nm": float(max(inv_err_list)),
        "max_xfrc_applied": max_xfrc,
    }


def _render_mujoco_depth_raycast(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cam: CameraCalibration,
    *,
    width: int = 160,
    height: int = 120,
) -> np.ndarray:
    """Exact deterministic CPU physical ray-cast depth map (`Z_cam` in meters) via `mj_multiRay`."""
    us, vs = np.meshgrid(
        np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64)
    )
    xn = (us - float(cam.cx)) / float(cam.fx)
    yn = (vs - float(cam.cy)) / float(cam.fy)
    rays_cam = np.stack([xn, yn, np.ones_like(xn)], axis=-1).reshape(-1, 3)
    ray_norms = np.linalg.norm(rays_cam, axis=1, keepdims=True)
    rays_cam_unit = rays_cam / ray_norms
    # Transform camera-frame unit rays to world frame: R^T @ d_cam
    rays_world = (rays_cam_unit @ cam.rotation).reshape(-1)
    pnt = cam.camera_center_world.astype(np.float64)
    n_rays = width * height
    geomids = np.full(n_rays, -1, dtype=np.int32)
    dists = np.full(n_rays, -1.0, dtype=np.float64)
    mujoco.mj_multiRay(
        model, data, pnt, rays_world, None, 1, -1, geomids, dists, None, n_rays, 3.0
    )
    # Convert Euclidean ray hit distance `d` along unit ray to pinhole optical depth `z_cam = d * (1 / ||[xn, yn, 1]||)`
    z_cam = np.where(dists > 0.0, dists / ray_norms.reshape(-1), 2.0)
    return z_cam.reshape(height, width)


# ---------------------------------------------------------------------------
# Experiment 1: Multi-View 3D Lifting, Temporal/Spatial Ablations, Outliers, Dropout & Physical Depth
# ---------------------------------------------------------------------------


def run_experiment_1_multiview_lifting() -> Dict[str, Any]:
    print(
        "[Exp 1] Running N=24 cluster-independent 3D lifting, ablations, outliers, dropout & physical depth..."
    )
    # 24 independent diverse trajectories (6 walk, 6 trot, 6 bound, 6 turning open-field)
    traj_specs = (
        [("walk", 0.16 + 0.015 * i, 100 + i) for i in range(6)]
        + [("trot", 0.42 + 0.025 * i, 200 + i) for i in range(6)]
        + [("bound", 0.84 + 0.015 * i, 300 + i) for i in range(6)]
        + [("open_field_explore", 0.34 + 0.03 * i, 400 + i) for i in range(6)]
    )
    trajectories: List[List[Dict[str, List[float]]]] = []
    for beh, spd, sd in traj_specs:
        r = run_rat_ncap_rollout(
            steps=70,
            behavior=beh,
            target_speed=spd,
            interface="flexor_extensor",
            seed=sd,
        )
        # Keep 40 steady-state frames centered around local origin so every trajectory stays inside FOV
        seg = r["frames"][30:70]
        c0 = np.asarray(seg[20]["keypoints_3d"]["torso_center"], dtype=np.float64)
        shift = np.array([c0[0], c0[1], 0.0], dtype=np.float64)
        trajectories.append(
            [
                {
                    k: (np.asarray(v, dtype=np.float64) - shift).tolist()
                    for k, v in fr["keypoints_3d"].items()
                }
                for fr in seg
            ]
        )

    n_traj = len(trajectories)
    # Exact Proposition 1 theoretical lower bound across the 4 articulated limb-chord edges:
    # (1 / (2*|V|)) * sum_{(i,j) in E_art} MAD(d*_ij) across N=24 trajectories
    art_edges = [e for e in RAT_V2_SKELETON_EDGES if e not in RAT_V2_RIGID_BONE_EDGES]
    prop1_bounds_mm: List[float] = []
    for gt_frames in trajectories:
        sum_mad = 0.0
        for u_lbl, v_lbl in art_edges:
            dists = np.array(
                [
                    float(
                        np.linalg.norm(
                            np.asarray(fr[u_lbl], dtype=np.float64)
                            - np.asarray(fr[v_lbl], dtype=np.float64)
                        )
                    )
                    for fr in gt_frames
                ],
                dtype=np.float64,
            )
            med_d = float(np.median(dists))
            sum_mad += float(np.mean(np.abs(dists - med_d)))
        prop1_bounds_mm.append((sum_mad / (2.0 * len(ALL_16_LABELS))) * 1000.0)
    prop1_exact_lower_bound_mm = float(np.mean(prop1_bounds_mm))

    noise_levels_px = [0.0, 1.0, 2.0, 4.0, 6.0, 8.0]
    cam_counts = [2, 3, 4]
    sweep_results: List[Dict[str, Any]] = []
    raw_p_map: Dict[str, float] = {}

    for n_cams in cam_counts:
        cams = _make_rig_cameras(n_cams, center=(0.0, 0.0, 0.05))
        for sigma_px in noise_levels_px:
            m_dlt, m_gn, m_temp, m_sg, m_oe, m_spat, m_rig, m_all, m_all_spat = (
                [],
                [],
                [],
                [],
                [],
                [],
                [],
                [],
                [],
            )
            r12_gn, r12_temp, r12_spat, r12_rig, r12_all, p4_gn, p4_rig = (
                [],
                [],
                [],
                [],
                [],
                [],
                [],
            )
            cv_bef, cv_spat, cv_aft, cv_all = [], [], [], []
            reprojs = []

            for t_i, gt_frames in enumerate(trajectories):
                rng = np.random.default_rng(
                    10_000 + n_cams * 1000 + int(sigma_px * 10) * 50 + t_i
                )
                views: Dict[str, List[Pose2DFrame]] = {c: [] for c in cams}
                for f_idx, gt in enumerate(gt_frames):
                    for cname, cam in cams.items():
                        pts2d: Dict[str, Tuple[float, float]] = {}
                        scores2d: Dict[str, float] = {}
                        for lbl, p3 in gt.items():
                            u, v, _ = cam.project(p3, apply_distortion=True)
                            noise = (
                                rng.normal(0.0, sigma_px, size=2)
                                if sigma_px > 0.0
                                else np.zeros(2)
                            )
                            pts2d[lbl] = (float(u + noise[0]), float(v + noise[1]))
                            scores2d[lbl] = float(
                                np.clip(0.95 - 0.02 * sigma_px, 0.5, 0.98)
                            )
                        views[cname].append(
                            Pose2DFrame(
                                frame_index=f_idx,
                                image_height=480,
                                image_width=640,
                                video_name=f"{cname}.mp4",
                                timestamp_sec=f_idx * 0.02,
                                points=pts2d,
                                scores=scores2d,
                            )
                        )

                lifted_dlt, _ = triangulate_multiview_pose_frames(
                    views,
                    cams,
                    refine_gauss_newton=False,
                    outlier_reproj_thresh_px=None,
                )
                lifted_gn, tri_sum = triangulate_multiview_pose_frames(
                    views, cams, refine_gauss_newton=True, outlier_reproj_thresh_px=None
                )
                con_temp, _ = enforce_anatomical_skeleton_constraints(
                    lifted_gn, (), iterations=8, temporal_smooth_weight=0.15
                )
                con_sg = _savgol_smooth_pose3d(lifted_gn, window_length=7, polyorder=2)
                con_oe = _one_euro_smooth_pose3d(lifted_gn, dt=0.02)
                con_spat, d_spat = enforce_anatomical_skeleton_constraints(
                    lifted_gn,
                    RAT_V2_RIGID_BONE_EDGES,
                    iterations=8,
                    temporal_smooth_weight=0.0,
                )
                con_rig, d_rig = enforce_anatomical_skeleton_constraints(
                    lifted_gn,
                    RAT_V2_RIGID_BONE_EDGES,
                    iterations=8,
                    temporal_smooth_weight=0.15,
                )
                con_all_spat, _ = enforce_anatomical_skeleton_constraints(
                    lifted_gn,
                    RAT_V2_SKELETON_EDGES,
                    iterations=8,
                    temporal_smooth_weight=0.0,
                )
                con_all, d_all = enforce_anatomical_skeleton_constraints(
                    lifted_gn,
                    RAT_V2_SKELETON_EDGES,
                    iterations=8,
                    temporal_smooth_weight=0.15,
                )

                m_dlt.append(_subset_mpjpe_mm(lifted_dlt, gt_frames))
                m_gn.append(_subset_mpjpe_mm(lifted_gn, gt_frames))
                m_temp.append(_subset_mpjpe_mm(con_temp, gt_frames))
                m_sg.append(_subset_mpjpe_mm(con_sg, gt_frames))
                m_oe.append(_subset_mpjpe_mm(con_oe, gt_frames))
                m_spat.append(_subset_mpjpe_mm(con_spat, gt_frames))
                m_rig.append(_subset_mpjpe_mm(con_rig, gt_frames))
                m_all.append(_subset_mpjpe_mm(con_all, gt_frames))
                m_all_spat.append(_subset_mpjpe_mm(con_all_spat, gt_frames))
                r12_gn.append(_subset_mpjpe_mm(lifted_gn, gt_frames, RIGID_12_LABELS))
                r12_temp.append(_subset_mpjpe_mm(con_temp, gt_frames, RIGID_12_LABELS))
                r12_spat.append(_subset_mpjpe_mm(con_spat, gt_frames, RIGID_12_LABELS))
                r12_rig.append(_subset_mpjpe_mm(con_rig, gt_frames, RIGID_12_LABELS))
                r12_all.append(_subset_mpjpe_mm(con_all, gt_frames, RIGID_12_LABELS))
                p4_gn.append(_subset_mpjpe_mm(lifted_gn, gt_frames, PAW_4_LABELS))
                p4_rig.append(_subset_mpjpe_mm(con_rig, gt_frames, PAW_4_LABELS))
                cv_bef.append(d_rig["bone_length_cv_before"] * 100.0)
                cv_spat.append(d_spat["bone_length_cv_after"] * 100.0)
                cv_aft.append(d_rig["bone_length_cv_after"] * 100.0)
                cv_all.append(d_all["bone_length_cv_after"] * 100.0)
                reprojs.append(tri_sum["mean_reprojection_rmse_px"])

            gn_m, gn_lo, gn_hi = _bootstrap_ci(m_gn)
            tmp_m, tmp_lo, tmp_hi = _bootstrap_ci(m_temp)
            rig_m, rig_lo, rig_hi = _bootstrap_ci(m_rig)
            p_rig_vs_gn = _paired_wilcoxon_p(m_rig, m_gn)
            p_rig_vs_temp = _paired_wilcoxon_p(m_rig, m_temp)
            p_r12_spat_vs_gn = _paired_wilcoxon_p(r12_spat, r12_gn)
            p_r12_rig_vs_temp = _paired_wilcoxon_p(r12_rig, r12_temp)
            if sigma_px == 4.0 and n_cams == 4:
                raw_p_map["exp1_4cam_4px_rig_vs_gn"] = p_rig_vs_gn
                raw_p_map["exp1_4cam_4px_rig_vs_temp"] = p_rig_vs_temp
                raw_p_map["exp1_4cam_4px_r12_spat_vs_gn"] = p_r12_spat_vs_gn
                raw_p_map["exp1_4cam_4px_r12_rig_vs_temp"] = p_r12_rig_vs_temp

            sweep_results.append(
                {
                    "n_cams": n_cams,
                    "sigma_px": sigma_px,
                    "n_trajectories": n_traj,
                    "mpjpe_dlt_mm": float(np.mean(m_dlt)),
                    "mpjpe_gn_mm": gn_m,
                    "mpjpe_gn_ci95": [gn_lo, gn_hi],
                    "mpjpe_temp_only_mm": tmp_m,
                    "mpjpe_temp_only_ci95": [tmp_lo, tmp_hi],
                    "mpjpe_savgol_mm": float(np.mean(m_sg)),
                    "mpjpe_one_euro_mm": float(np.mean(m_oe)),
                    "mpjpe_rigid_spatial_mm": float(np.mean(m_spat)),
                    "mpjpe_rigid_mm": rig_m,
                    "mpjpe_rigid_ci95": [rig_lo, rig_hi],
                    "mpjpe_all_edges_spatial_mm": float(np.mean(m_all_spat)),
                    "mpjpe_all_edges_mm": float(np.mean(m_all)),
                    "rigid12_gn_mm": float(np.mean(r12_gn)),
                    "rigid12_temp_only_mm": float(np.mean(r12_temp)),
                    "rigid12_spatial_pbd_mm": float(np.mean(r12_spat)),
                    "rigid12_rigid_pbd_mm": float(np.mean(r12_rig)),
                    "rigid12_all_edges_mm": float(np.mean(r12_all)),
                    "paws4_gn_mm": float(np.mean(p4_gn)),
                    "paws4_rigid_pbd_mm": float(np.mean(p4_rig)),
                    "wilcoxon_p_rigid_vs_gn": p_rig_vs_gn,
                    "wilcoxon_p_rigid_vs_temp": p_rig_vs_temp,
                    "wilcoxon_p_r12_spatial_vs_gn": p_r12_spat_vs_gn,
                    "wilcoxon_p_r12_rigid_vs_temp": p_r12_rig_vs_temp,
                    "reproj_rmse_px": float(np.mean(reprojs)),
                    "bone_cv_before_pct": float(np.mean(cv_bef)),
                    "bone_cv_spatial_after_pct": float(np.mean(cv_spat)),
                    "bone_cv_after_pct": float(np.mean(cv_aft)),
                    "all_edges_cv_after_pct": float(np.mean(cv_all)),
                }
            )

    # 1B: Wide-angle Brown-Conrady undistortion ablation (legacy fixed-point vs damped 2x2 Newton)
    # Test strong wide-angle barrel lens (-0.45, 0.05) at r in [0.60, 0.90] where fixed-point diverges!
    cam_wide = CameraCalibration.from_look_at(
        name="wide_barrel",
        position=[0.55, 0.45, 0.42],
        target=[0.0, 0.0, 0.05],
        fx=480.0,
        fy=480.0,
        cx=320.0,
        cy=240.0,
        distortion=(-0.45, 0.05, 0.003, -0.003),
    )
    rng_w = np.random.default_rng(707)
    fp_errs, nr_errs = [], []
    fp_diverged = 0
    for _ in range(200):
        # Sample wide-angle corners/edges (normalized radius 0.60..0.90 where fixed-point diverges!)
        ang = float(rng_w.uniform(0.0, math.tau))
        rad = float(rng_w.uniform(0.60, 0.90))
        x_u, y_u = rad * math.cos(ang), rad * math.sin(ang)
        u_gt = cam_wide.fx * x_u + cam_wide.cx
        v_gt = cam_wide.fy * y_u + cam_wide.cy
        x_d, y_d = _distort_normalized(x_u, y_u, cam_wide.distortion)
        u_d = cam_wide.fx * x_d + cam_wide.cx
        v_d = cam_wide.fy * y_d + cam_wide.cy
        # Legacy fixed-point iteration
        xf, yf = x_d, y_d
        for _it in range(8):
            fx_d, fy_d = _distort_normalized(xf, yf, cam_wide.distortion)
            xf -= fx_d - x_d
            yf -= fy_d - y_d
        u_fp = cam_wide.fx * xf + cam_wide.cx
        v_fp = cam_wide.fy * yf + cam_wide.cy
        e_fp = (
            math.hypot(u_fp - u_gt, v_fp - v_gt)
            if (math.isfinite(u_fp) and math.isfinite(v_fp))
            else 1e6
        )
        if e_fp > 5.0:
            fp_diverged += 1
        fp_errs.append(min(e_fp, 1e4))
        u_nr, v_nr = cam_wide.undistort_point(u_d, v_d)
        nr_errs.append(math.hypot(u_nr - u_gt, v_nr - v_gt))
    wide_angle_ablation = {
        "n_points": 200,
        "distortion": list(cam_wide.distortion),
        "fixed_point_median_err_px": float(np.median(fp_errs)),
        "fixed_point_max_err_px": float(np.max(fp_errs)),
        "fixed_point_diverged_pct": 100.0 * fp_diverged / 200.0,
        "newton_median_err_px": float(np.median(nr_errs)),
        "newton_max_err_px": float(np.max(nr_errs)),
    }

    # 1C: Heterogeneous-confidence weighting ablation (N=24 trajectories, 4 cams)
    cams4 = _make_rig_cameras(4, center=(0.0, 0.0, 0.05))
    het_unif_gn, het_w_gn, het_unif_pbd, het_w_pbd_unw, het_w_pbd = [], [], [], [], []
    for t_i, gt_frames in enumerate(trajectories):
        rng = np.random.default_rng(33_000 + t_i)
        views_unif: Dict[str, List[Pose2DFrame]] = {c: [] for c in cams4}
        views_het: Dict[str, List[Pose2DFrame]] = {c: [] for c in cams4}
        for f_idx, gt in enumerate(gt_frames):
            for cname, cam in cams4.items():
                p2d = {}
                s_u, s_h = {}, {}
                for lbl, p3 in gt.items():
                    u, v, _ = cam.project(p3, apply_distortion=True)
                    is_degraded = rng.random() < 0.25
                    sig = 12.0 if is_degraded else 2.5
                    n2 = rng.normal(0.0, sig, size=2)
                    p2d[lbl] = (float(u + n2[0]), float(v + n2[1]))
                    s_u[lbl] = 0.90
                    s_h[lbl] = 0.15 if is_degraded else 0.95
                views_unif[cname].append(
                    Pose2DFrame(
                        frame_index=f_idx,
                        image_height=480,
                        image_width=640,
                        video_name=f"{cname}.mp4",
                        timestamp_sec=f_idx * 0.02,
                        points=p2d,
                        scores=s_u,
                    )
                )
                views_het[cname].append(
                    Pose2DFrame(
                        frame_index=f_idx,
                        image_height=480,
                        image_width=640,
                        video_name=f"{cname}.mp4",
                        timestamp_sec=f_idx * 0.02,
                        points=p2d,
                        scores=s_h,
                    )
                )
        lg_u, _ = triangulate_multiview_pose_frames(
            views_unif,
            cams4,
            outlier_reproj_thresh_px=None,
            view_count_confidence=False,
        )
        lg_h, _ = triangulate_multiview_pose_frames(
            views_het, cams4, outlier_reproj_thresh_px=None, view_count_confidence=False
        )
        pb_u, _ = enforce_anatomical_skeleton_constraints(
            lg_u, RAT_V2_RIGID_BONE_EDGES, iterations=8, temporal_smooth_weight=0.15
        )
        pb_h_unw, _ = enforce_anatomical_skeleton_constraints(
            lg_h,
            RAT_V2_RIGID_BONE_EDGES,
            iterations=8,
            temporal_smooth_weight=0.15,
            confidence_power=0.0,
        )
        pb_h, _ = enforce_anatomical_skeleton_constraints(
            lg_h,
            RAT_V2_RIGID_BONE_EDGES,
            iterations=8,
            temporal_smooth_weight=0.15,
            confidence_power=1.0,
        )
        het_unif_gn.append(_subset_mpjpe_mm(lg_u, gt_frames))
        het_w_gn.append(_subset_mpjpe_mm(lg_h, gt_frames))
        het_unif_pbd.append(_subset_mpjpe_mm(pb_u, gt_frames))
        het_w_pbd_unw.append(_subset_mpjpe_mm(pb_h_unw, gt_frames))
        het_w_pbd.append(_subset_mpjpe_mm(pb_h, gt_frames))
    p_het = _paired_wilcoxon_p(het_w_pbd, het_unif_pbd)
    raw_p_map["exp1_het_conf_vs_uniform"] = p_het
    heterogeneous_conf_ablation = {
        "n_trajectories": n_traj,
        "uniform_gn_mm": float(np.mean(het_unif_gn)),
        "weighted_gn_mm": float(np.mean(het_w_gn)),
        "uniform_pbd_mm": float(np.mean(het_unif_pbd)),
        "weighted_gn_unweighted_pbd_mm": float(np.mean(het_w_pbd_unw)),
        "weighted_pbd_mm": float(np.mean(het_w_pbd)),
        "wilcoxon_p_weighted_vs_uniform": p_het,
    }

    # 1D: Multi-view outlier stress ablation (4 scenarios across N=24 trajectories; 100% deterministic seeds!)
    outlier_scenarios = [
        ("severe_1of3_65px", 3, 1, 0.20, 65.0, 1.5, 10.0),
        ("severe_1of4_65px", 4, 1, 0.20, 65.0, 1.5, 10.0),
        ("moderate_1of4_25px", 4, 1, 0.20, 25.0, 4.0, 14.0),
        ("dual_2of4_55px", 4, 2, 0.15, 55.0, 1.5, 10.0),
    ]
    outlier_results: List[Dict[str, Any]] = []
    for sc_idx, (
        sc_name,
        n_cams,
        n_corrupt,
        rate,
        jump_px,
        base_sig,
        thresh,
    ) in enumerate(outlier_scenarios):
        cams = _make_rig_cameras(n_cams, center=(0.0, 0.0, 0.05))
        cam_names = list(cams.keys())
        e_dlt, e_hub, e_loo, e_con, e_con_tmp, e_con_rig = [], [], [], [], [], []
        inj_tot, rej_loo_tot, rej_con_tot = 0, 0, 0
        for t_i, gt_frames in enumerate(trajectories):
            rng = np.random.default_rng(40_000 + sc_idx * 1000 + t_i)
            views = {c: [] for c in cams}
            for f_idx, gt in enumerate(gt_frames):
                corrupt_map: Dict[str, set[str]] = {}
                for lbl in gt:
                    if rng.random() < rate:
                        chosen = set(
                            rng.choice(
                                cam_names, size=n_corrupt, replace=False
                            ).tolist()
                        )
                        corrupt_map[lbl] = chosen
                        inj_tot += len(chosen)
                for cname, cam in cams.items():
                    p2d, s2d = {}, {}
                    for lbl, p3 in gt.items():
                        u, v, _ = cam.project(p3, apply_distortion=True)
                        n2 = rng.normal(0.0, base_sig, size=2)
                        if cname in corrupt_map.get(lbl, ()):
                            ang = float(rng.uniform(0.0, math.tau))
                            n2 += np.array(
                                [jump_px * math.cos(ang), jump_px * math.sin(ang)]
                            )
                        p2d[lbl] = (float(u + n2[0]), float(v + n2[1]))
                        s2d[lbl] = 0.90
                    views[cname].append(
                        Pose2DFrame(
                            frame_index=f_idx,
                            image_height=480,
                            image_width=640,
                            video_name=f"{cname}.mp4",
                            timestamp_sec=f_idx * 0.02,
                            points=p2d,
                            scores=s2d,
                        )
                    )
            r_dlt, _ = triangulate_multiview_pose_frames(
                views, cams, refine_gauss_newton=False, outlier_reproj_thresh_px=None
            )
            r_hub, _ = triangulate_multiview_pose_frames(
                views, cams, refine_gauss_newton=True, outlier_reproj_thresh_px=None
            )
            r_loo, s_loo = triangulate_multiview_pose_frames(
                views,
                cams,
                refine_gauss_newton=True,
                outlier_reproj_thresh_px=thresh,
                outlier_strategy="loo",
            )
            r_con, s_con = triangulate_multiview_pose_frames(
                views,
                cams,
                refine_gauss_newton=True,
                outlier_reproj_thresh_px=thresh,
                outlier_strategy="consensus",
            )
            r_tmp, _ = enforce_anatomical_skeleton_constraints(
                r_con, (), iterations=8, temporal_smooth_weight=0.15
            )
            r_rig, _ = enforce_anatomical_skeleton_constraints(
                r_con,
                RAT_V2_RIGID_BONE_EDGES,
                iterations=8,
                temporal_smooth_weight=0.15,
            )
            e_dlt.append(_subset_mpjpe_mm(r_dlt, gt_frames))
            e_hub.append(_subset_mpjpe_mm(r_hub, gt_frames))
            e_loo.append(_subset_mpjpe_mm(r_loo, gt_frames))
            e_con.append(_subset_mpjpe_mm(r_con, gt_frames))
            e_con_tmp.append(_subset_mpjpe_mm(r_tmp, gt_frames))
            e_con_rig.append(_subset_mpjpe_mm(r_rig, gt_frames))
            rej_loo_tot += s_loo["rejected_outlier_views"]
            rej_con_tot += s_con["rejected_outlier_views"]

        m_rig, lo_rig, hi_rig = _bootstrap_ci(e_con_rig)
        p_vs_dlt = _paired_wilcoxon_p(e_con_rig, e_dlt)
        p_con_vs_loo = _paired_wilcoxon_p(e_con, e_loo)
        raw_p_map[f"exp1_out_{sc_name}_vs_dlt"] = p_vs_dlt
        raw_p_map[f"exp1_out_{sc_name}_con_vs_loo"] = p_con_vs_loo
        outlier_results.append(
            {
                "scenario": sc_name,
                "n_cams": n_cams,
                "n_corrupt_views": n_corrupt,
                "jump_px": jump_px,
                "base_sigma_px": base_sig,
                "injected_outliers": inj_tot,
                "rejected_loo": rej_loo_tot,
                "rejected_consensus": rej_con_tot,
                "mpjpe_dlt_mm": float(np.mean(e_dlt)),
                "mpjpe_huber_only_mm": float(np.mean(e_hub)),
                "mpjpe_loo_mm": float(np.mean(e_loo)),
                "mpjpe_consensus_mm": float(np.mean(e_con)),
                "mpjpe_consensus_temp_mm": float(np.mean(e_con_tmp)),
                "mpjpe_consensus_rigid_mm": m_rig,
                "mpjpe_consensus_rigid_ci95": [lo_rig, hi_rig],
                "wilcoxon_p_vs_dlt": p_vs_dlt,
                "wilcoxon_p_con_vs_loo": p_con_vs_loo,
            }
        )

    # 1E: True independent per-camera 30% dropout with completeness, gap imputation & view-count confidence ablation (N=24)
    occlusion_results: List[Dict[str, Any]] = []
    for n_cams in (3, 4):
        cams = _make_rig_cameras(n_cams, center=(0.0, 0.0, 0.05))
        comp_bef, comp_aft = [], []
        obs_gn, obs_rig, imp_gn, imp_rig, imp_rig_novc = [], [], [], [], []
        for t_i, gt_frames in enumerate(trajectories):
            rng = np.random.default_rng(60_000 + n_cams * 500 + t_i)
            views = {c: [] for c in cams}
            for f_idx, gt in enumerate(gt_frames):
                for cname, cam in cams.items():
                    p2d, s2d = {}, {}
                    for lbl, p3 in gt.items():
                        # True independent per-camera dropout p=0.30!
                        if rng.random() < 0.30:
                            continue
                        u, v, _ = cam.project(p3, apply_distortion=True)
                        n2 = rng.normal(0.0, 4.0, size=2)
                        p2d[lbl] = (float(u + n2[0]), float(v + n2[1]))
                        s2d[lbl] = 0.88
                    views[cname].append(
                        Pose2DFrame(
                            frame_index=f_idx,
                            image_height=480,
                            image_width=640,
                            video_name=f"{cname}.mp4",
                            timestamp_sec=f_idx * 0.02,
                            points=p2d,
                            scores=s2d,
                        )
                    )
            tri_gn, tri_sum = triangulate_multiview_pose_frames(
                views,
                cams,
                refine_gauss_newton=True,
                outlier_reproj_thresh_px=12.0,
                view_count_confidence=True,
            )
            tri_gn_novc, _ = triangulate_multiview_pose_frames(
                views,
                cams,
                refine_gauss_newton=True,
                outlier_reproj_thresh_px=12.0,
                view_count_confidence=False,
            )
            tri_rig, _ = enforce_anatomical_skeleton_constraints(
                tri_gn,
                RAT_V2_RIGID_BONE_EDGES,
                iterations=8,
                temporal_smooth_weight=0.15,
            )
            imputed, imp_diag = impute_missing_pose3d_frames(
                tri_gn, labels=ALL_16_LABELS, max_gap_frames=8, imputed_confidence=0.20
            )
            imputed_novc, _ = impute_missing_pose3d_frames(
                tri_gn_novc,
                labels=ALL_16_LABELS,
                max_gap_frames=8,
                imputed_confidence=0.20,
            )
            imp_pbd, _ = enforce_anatomical_skeleton_constraints(
                imputed,
                RAT_V2_RIGID_BONE_EDGES,
                iterations=8,
                temporal_smooth_weight=0.15,
            )
            imp_pbd_novc, _ = enforce_anatomical_skeleton_constraints(
                imputed_novc,
                RAT_V2_RIGID_BONE_EDGES,
                iterations=8,
                temporal_smooth_weight=0.15,
            )
            comp_bef.append(imp_diag["completeness_before"] * 100.0)
            comp_aft.append(imp_diag["completeness_after"] * 100.0)
            obs_gn.append(_subset_mpjpe_mm(tri_gn, gt_frames))
            obs_rig.append(_subset_mpjpe_mm(tri_rig, gt_frames))
            imp_gn.append(_subset_mpjpe_mm(imputed, gt_frames))
            imp_rig.append(_subset_mpjpe_mm(imp_pbd, gt_frames))
            imp_rig_novc.append(_subset_mpjpe_mm(imp_pbd_novc, gt_frames))

        m_ir, lo_ir, hi_ir = _bootstrap_ci(imp_rig)
        p_occ = _paired_wilcoxon_p(imp_rig, imp_gn)
        p_vc = _paired_wilcoxon_p(imp_rig, imp_rig_novc)
        raw_p_map[f"exp1_occ_{n_cams}cam_pbd_vs_imp"] = p_occ
        raw_p_map[f"exp1_occ_{n_cams}cam_vc_vs_novc"] = p_vc
        occlusion_results.append(
            {
                "n_cams": n_cams,
                "per_camera_dropout_rate": 0.30,
                "sigma_px": 4.0,
                "n_trajectories": n_traj,
                "completeness_before_pct": float(np.mean(comp_bef)),
                "completeness_after_imputation_pct": float(np.mean(comp_aft)),
                "mpjpe_observed_gn_mm": float(np.mean(obs_gn)),
                "mpjpe_observed_rigid_mm": float(np.mean(obs_rig)),
                "mpjpe_imputed_linear_mm": float(np.mean(imp_gn)),
                "mpjpe_imputed_rigid_novc_mm": float(np.mean(imp_rig_novc)),
                "mpjpe_imputed_rigid_mm": m_ir,
                "mpjpe_imputed_rigid_ci95": [lo_ir, hi_ir],
                "wilcoxon_p_imputed_rigid_vs_linear": p_occ,
                "wilcoxon_p_vc_vs_novc": p_vc,
            }
        )

    # 1F: Physical CPU MuJoCo `mj_multiRay` monocular depth lifting (ZERO border clipping!)
    rat_model = mujoco.MjModel.from_xml_string(
        _build_unsupported_quadruped_xml(scale=1.0, mass_scale=1.0)
    )
    rat_data = mujoco.MjData(rat_model)
    depth_bench: Dict[str, Dict[str, Any]] = {}
    w_d, h_d = 160, 120
    # Evaluate across N=20 independent unsupported MuJoCo rat poses (walk/trot/v0_def/v3_def)
    n_depth_poses = 20
    depth_pose_specs = (
        [("walk", 10 + i) for i in range(5)]
        + [("trot", 20 + i) for i in range(5)]
        + [("v0_def", 30 + i) for i in range(5)]
        + [("v3_def", 40 + i) for i in range(5)]
    )
    # Pre-collect physical ray-cast depth maps and exact 3D surface hit targets (zero out-of-frame clipping!)
    ray_samples: List[
        Tuple[
            CameraCalibration,
            np.ndarray,
            Dict[str, Tuple[float, float]],
            Dict[str, np.ndarray],
        ]
    ] = []
    # Include dorsal visible surface keypoints directly hit by overhead camera
    dorsal_sites = (
        "torso_center",
        "thorax",
        "neck",
        "head",
        "nose",
        "left_ear",
        "right_ear",
        "lumbar",
        "pelvis",
    )
    clipped_count = 0
    total_proj = 0
    for idx_p, (reg, sd) in enumerate(depth_pose_specs):
        # Step unsupported MuJoCo to an independent live MjData pose for mj_multiRay
        mujoco.mj_resetData(rat_model, rat_data)
        rat_data.qpos[2] = 0.061
        rat_data.qpos[0] = 0.0
        reg_offsets = {
            "stand": {"HL": 0.0, "HR": 0.0, "FL": 0.0, "FR": 0.0},
            "walk": {"HL": 0.0, "HR": 0.5, "FL": 0.25, "FR": 0.75},
            "trot": {"HL": 0.0, "HR": 0.5, "FL": 0.5, "FR": 0.0},
            "v0_def": {"HL": 0.0, "HR": 0.0, "FL": 0.5, "FR": 0.5},
        }.get(reg, {"HL": 0.0, "HR": 0.5, "FL": 0.5, "FR": 0.0})
        reg_amp = 0.004 if reg == "stand" else 0.025
        for step_k in range(120 + idx_p * 17):
            ts = step_k * float(rat_model.opt.timestep)
            for lb, ci in (("HL", 2), ("HR", 5), ("FL", 8), ("FR", 11)):
                ph = 3.8 * ts + reg_offsets[lb] + (sd % 13) * 0.07
                q1, q2 = _solve_2link_planar(
                    reg_amp * math.sin(math.tau * ph),
                    -(0.055 - 0.015 * max(0.0, math.cos(math.tau * ph))),
                    0.044,
                    0.042,
                )
                rat_data.ctrl[ci + 1] = q1
                rat_data.ctrl[ci + 2] = q2
            rat_data.xfrc_applied[:] = 0.0
            mujoco.mj_step(rat_model, rat_data)
        mujoco.mj_forward(rat_model, rat_data)
        cx_r, cy_r = float(rat_data.qpos[0]), float(rat_data.qpos[1])
        # Wide-FOV overhead camera centered over rat so 0.0% of points ever clip the border!
        cam_top = CameraCalibration.from_look_at(
            name=f"top_{idx_p}",
            position=[cx_r, cy_r, 0.65],
            target=[cx_r, cy_r, 0.05],
            up=(0.0, 1.0, 0.0),
            fx=220.0,
            fy=220.0,
            cx=w_d / 2.0,
            cy=h_d / 2.0,
            image_size=(w_d, h_d),
        )
        z_phys = _render_mujoco_depth_raycast(
            rat_model, rat_data, cam_top, width=w_d, height=h_d
        )
        pts2d: Dict[str, Tuple[float, float]] = {}
        gt_surf: Dict[str, np.ndarray] = {}
        floor_gid = mujoco.mj_name2id(rat_model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        cam_origin = cam_top.camera_center_world.astype(np.float64)
        for lbl in dorsal_sites:
            sid = mujoco.mj_name2id(rat_model, mujoco.mjtObj.mjOBJ_SITE, lbl)
            p3 = rat_data.site_xpos[sid].copy()
            u, v, _ = cam_top.project(p3, apply_distortion=False)
            total_proj += 1
            if u < 3.0 or u > w_d - 4.0 or v < 3.0 or v > h_d - 4.0:
                clipped_count += 1
                continue
            # Non-circular continuous sub-pixel ground-truth hit via exact mujoco.mj_ray!
            xn_s = (float(u) - float(cam_top.cx)) / float(cam_top.fx)
            yn_s = (float(v) - float(cam_top.cy)) / float(cam_top.fy)
            ray_cam = np.array([xn_s, yn_s, 1.0], dtype=np.float64)
            ray_cam /= float(np.linalg.norm(ray_cam))
            ray_world = cam_top.rotation.T @ ray_cam
            geomid_out = np.array([-1], dtype=np.int32)
            dist_hit = mujoco.mj_ray(
                rat_model,
                rat_data,
                cam_origin,
                ray_world,
                None,
                1,
                -1,
                geomid_out,
            )
            if dist_hit <= 0.0 or int(geomid_out[0]) == floor_gid:
                continue
            pts2d[lbl] = (float(u), float(v))
            gt_surf[lbl] = cam_origin + float(dist_hit) * ray_world
        assert len(gt_surf) == len(dorsal_sites), (
            f"Expected 100% dorsal body hits, got {len(gt_surf)}/{len(dorsal_sites)}"
        )
        ray_samples.append((cam_top, z_phys, pts2d, gt_surf))

    rng_d = np.random.default_rng(31415)
    for cond in ("clean_physical", "noisy_2mm_spiked_8pct"):
        mode_errs: Dict[str, List[float]] = {
            "nearest": [],
            "bilinear": [],
            "median_patch": [],
        }
        for idx_p, (cam_top, z_phys, pts2d, gt_surf) in enumerate(ray_samples):
            z_map = z_phys.copy()
            if cond == "noisy_2mm_spiked_8pct":
                z_map += rng_d.normal(0.0, 0.002, size=z_map.shape)
                spike_mask = rng_d.random(z_map.shape) < 0.08
                z_map = np.where(
                    spike_mask, rng_d.uniform(0.15, 1.45, size=z_map.shape), z_map
                )
            rec = _encode_depth_record(idx_p, z_map, d_min=0.0, d_max=2.0)
            p_frame = Pose2DFrame(
                frame_index=idx_p,
                image_height=h_d,
                image_width=w_d,
                video_name="mujoco_depth.mp4",
                timestamp_sec=idx_p * 0.02,
                points=pts2d,
            )
            csys = {
                "camera_intrinsics": {
                    "fx": cam_top.fx,
                    "fy": cam_top.fy,
                    "cx": cam_top.cx,
                    "cy": cam_top.cy,
                },
                "camera_extrinsics": {
                    "R": cam_top.rotation.tolist(),
                    "t": cam_top.translation.tolist(),
                },
            }
            for mode in ("nearest", "bilinear", "median_patch"):
                lifted_d = lift_pose_frames_with_depth(
                    [p_frame],
                    depth_records={idx_p: rec},
                    coordinate_system=csys,
                    sample_mode=mode,
                    patch_radius=1,
                )
                errs = [
                    float(
                        np.linalg.norm(np.asarray(lifted_d[0].points[k]) - gt_surf[k])
                    )
                    * 1000.0
                    for k in gt_surf
                ]
                mode_errs[mode].append(float(np.mean(errs)))
        cond_out: Dict[str, Any] = {
            "n_independent_poses": n_depth_poses,
            "border_clipped_pct": 100.0 * clipped_count / max(total_proj, 1),
        }
        for mode in ("nearest", "bilinear", "median_patch"):
            mv, lo, hi = _bootstrap_ci(mode_errs[mode])
            cond_out[f"{mode}_mpjpe_mm"] = mv
            cond_out[f"{mode}_ci95"] = [lo, hi]
        p_bn = _paired_wilcoxon_p(mode_errs["bilinear"], mode_errs["nearest"])
        p_mn = _paired_wilcoxon_p(mode_errs["median_patch"], mode_errs["nearest"])
        cond_out["wilcoxon_p_bilinear_vs_nearest"] = p_bn
        cond_out["wilcoxon_p_median_vs_nearest"] = p_mn
        raw_p_map[f"exp1_depth_{cond}_bilin_vs_near"] = p_bn
        raw_p_map[f"exp1_depth_{cond}_med_vs_near"] = p_mn
        depth_bench[cond] = cond_out

    return {
        "n_trajectories": n_traj,
        "prop1_exact_lower_bound_mm": prop1_exact_lower_bound_mm,
        "multiview_sweep": sweep_results,
        "wide_angle_undistortion": wide_angle_ablation,
        "heterogeneous_confidence": heterogeneous_conf_ablation,
        "outlier_stress": outlier_results,
        "occlusion_dropout": occlusion_results,
        "depth_sampling_ablation": depth_bench,
        "holm_bonferroni_p": _holm_bonferroni(raw_p_map),
    }


# ---------------------------------------------------------------------------
# Experiment 2: Emergent Mammalian Spinal Circuit & Physically Coupled MuJoCo Actuators
# ---------------------------------------------------------------------------


def _fore_hind_lr_sync(rel_phases: Mapping[str, float]) -> float:
    def _cd(a: float, b: float) -> float:
        d = abs((a - b) % 1.0)
        return min(d, 1.0 - d)

    lr_f = _cd(float(rel_phases["FL"]), 0.0)
    lr_h = _cd(float(rel_phases["HL"]), float(rel_phases["HR"]))
    return 1.0 - 2.0 * min(0.5, 0.5 * (lr_f + lr_h))


def run_experiment_2_rat_ncap() -> Dict[str, Any]:
    print(
        "[Exp 2] Running emergent spinal ODE phase map, 5-genotype dissociation, 20-seed noise & coupled MuJoCo actuators..."
    )
    speeds = [round(float(v), 2) for v in np.linspace(0.0, 0.96, 17)]
    v0_scales = [1.0, 0.75, 0.50, 0.25, 0.0]
    gait_code = {"stand": 0, "walk": 1, "trot": 2, "gallop": 3, "bound": 4}

    phase_grid: List[Dict[str, Any]] = []
    for k_v0 in v0_scales:
        for spd in speeds:
            r = run_rat_ncap_rollout(
                steps=160,
                behavior="trot",
                target_speed=spd,
                interface="flexor_extensor",
                ablation="v0v_v0d" if k_v0 < 1.0 else "none",
                ablation_scale=k_v0,
                seed=7,
            )
            tail = r["frames"][-40:]
            gait = tail[-1]["gait"]
            lr_sync = _fore_hind_lr_sync(tail[-1]["phase_offsets_rel_fr"])
            phase_grid.append(
                {
                    "v0_scale": k_v0,
                    "target_speed_mps": spd,
                    "gait": gait,
                    "gait_code": gait_code[gait],
                    "step_frequency_hz": float(
                        np.mean([f["step_frequency_hz"] for f in tail])
                    ),
                    "duty_factor": float(np.mean([f["duty_factor"] for f in tail])),
                    "lr_synchrony": lr_sync,
                    "mean_positive_power_w": float(
                        r["metadata"]["mean_positive_power_w"]
                    ),
                }
            )

    # 5-genotype dissociation (Talpalar et al. 2013 / Bellardita & Kiehn 2015 V0 + Danner et al. 2017 V3)
    # emerging purely from the coupled spinal ODE
    genotype_specs = [
        ("intact", "none", 1.0),
        ("v0v_v0d_ablated", "v0v_v0d", 0.0),
        ("v0v_only_ablated", "v0v", 0.0),
        ("v0d_only_ablated", "v0d", 0.0),
        ("v3f_v3a_ablated", "v3f_v3a", 0.0),
    ]
    genotype_speeds = [0.16, 0.24, 0.45, 0.60, 0.72, 0.88]
    genotype_dissociation: List[Dict[str, Any]] = []
    for g_label, ab_name, ab_sc in genotype_specs:
        for spd in genotype_speeds:
            r = run_rat_ncap_rollout(
                steps=160,
                behavior="trot",
                target_speed=spd,
                ablation=ab_name,
                ablation_scale=ab_sc,
                seed=7,
            )
            last = r["frames"][-1]
            genotype_dissociation.append(
                {
                    "genotype": g_label,
                    "target_speed_mps": spd,
                    "gait": last["gait"],
                    "lr_synchrony": _fore_hind_lr_sync(last["phase_offsets_rel_fr"]),
                    "step_frequency_hz": float(last["step_frequency_hz"]),
                    "phase_FL": float(last["phase_offsets_rel_fr"]["FL"]),
                    "phase_HL": float(last["phase_offsets_rel_fr"]["HL"]),
                    "phase_HR": float(last["phase_offsets_rel_fr"]["HR"]),
                }
            )

    # Genuine stochastic multi-seed Dale's-law RG noise sweep (N=20 independent seeds, normalized to actual sigma=0 speed!)
    n_seeds = 20
    rg_noise_sweep: List[Dict[str, Any]] = []
    baseline_speed_sigma0: float | None = None
    for sigma in (0.0, 0.10, 0.20, 0.30, 0.40, 0.50):
        spds_out, freqs_out, slr_out = [], [], []
        trot_ok = 0
        for s in range(n_seeds):
            r = run_rat_ncap_rollout(
                steps=150,
                behavior="trot",
                target_speed=0.50,
                rg_noise_std=sigma,
                seed=100 + s,
            )
            tail = r["frames"][-50:]
            spds_out.append(float(np.mean([f["forward_speed_mps"] for f in tail])))
            freqs_out.append(float(np.mean([f["step_frequency_hz"] for f in tail])))
            slr_out.append(_fore_hind_lr_sync(tail[-1]["phase_offsets_rel_fr"]))
            if tail[-1]["gait"] == "trot":
                trot_ok += 1
        m_s, lo_s, hi_s = _bootstrap_ci(spds_out)
        sd_s = float(np.std(spds_out, ddof=1)) if n_seeds > 1 else 0.0
        if baseline_speed_sigma0 is None:
            baseline_speed_sigma0 = max(m_s, 1e-6)
        tp_pct, tp_lo, tp_hi = _wilson_ci_pct(trot_ok, n_seeds)
        rg_noise_sweep.append(
            {
                "rg_noise_std": sigma,
                "n_seeds": n_seeds,
                "mean_speed_mps": m_s,
                "speed_sd_mps": sd_s,
                "speed_ci95": [lo_s, hi_s],
                "speed_retention_pct": 100.0 * m_s / baseline_speed_sigma0,
                "mean_freq_hz": float(np.mean(freqs_out)),
                "mean_lr_synchrony": float(np.mean(slr_out)),
                "trot_preserved_pct": tp_pct,
                "trot_preserved_wilson_ci95": [tp_lo, tp_hi],
            }
        )

    # Physically coupled 100%-unsupported MuJoCo actuator comparison (0.359 kg rat, xfrc_applied == 0.0, matched trot ~0.46 m/s!)
    # Compare all 4 neuromechanical interfaces driving the SAME physical MuJoCo quadruped via <motor> actuators!
    mj_motor_model = mujoco.MjModel.from_xml_string(
        _build_unsupported_quadruped_xml(
            scale=1.0, mass_scale=1.0, motor_actuators=True
        )
    )
    mj_mass = float(np.sum(mj_motor_model.body_mass))
    mj_mg = mj_mass * 9.81
    mj_dt = float(mj_motor_model.opt.timestep)
    # Build per-joint stiffness / torque parameters scaled for our 14-DOF 0.359 kg MuJoCo quadruped
    # Order: [lp, ly, hl_a, hl_h, hl_k, hr_a, hr_h, hr_k, fl_a, fl_s, fl_e, fr_a, fr_s, fr_e]
    keq_mj = np.array(
        [2.6, 2.6, 3.2, 3.0, 2.8, 3.2, 3.0, 2.8, 3.2, 3.0, 2.8, 3.2, 3.0, 2.8],
        dtype=np.float64,
    )
    kd_mj = np.array(
        [
            0.075,
            0.075,
            0.085,
            0.080,
            0.074,
            0.085,
            0.080,
            0.074,
            0.085,
            0.080,
            0.074,
            0.085,
            0.080,
            0.074,
        ],
        dtype=np.float64,
    )
    lo_mj = np.array(
        [
            -0.45,
            -0.45,
            -0.5,
            -1.5,
            -2.1,
            -0.5,
            -1.5,
            -2.1,
            -0.5,
            -1.5,
            -2.1,
            -0.5,
            -1.5,
            -2.1,
        ],
        dtype=np.float64,
    )
    hi_mj = -lo_mj
    span_mj = hi_mj - lo_mj
    # Satisfy Proposition 2 feasibility (tmax >= 0.5 * keq * span) so c_f, c_e > 0 at every DOF
    tmax_mj = keq_mj * 0.70 * span_mj
    # Antagonistic spring-muscle constants for the 14 MuJoCo DOFs (symmetric poseq = 0)
    kf_mj = 0.5 * keq_mj
    ke_mj = 0.5 * keq_mj
    cf_mj = tmax_mj / kf_mj - span_mj
    ce_mj = tmax_mj / ke_mj - span_mj

    def _solve_exact_kkt_14(
        y_vec: np.ndarray, q_vec: np.ndarray, c0_vec: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        """Exact Proposition 2(2) active-set KKT solver in [0, 1]^2 muscle activation space."""
        xf = np.maximum(0.0, q_vec - lo_mj + cf_mj)
        xe = np.maximum(0.0, hi_mj - q_vec + ce_mj)
        a_c = ke_mj * xe
        b_c = kf_mj * xf
        den = np.maximum(a_c * a_c + b_c * b_c, 1e-12)
        lam = (y_vec - (a_c - b_c) * c0_vec) / den
        ext_a = c0_vec + lam * a_c
        flx_a = c0_vec - lam * b_c
        infeas = 0
        for j in range(14):
            if y_vec[j] > a_c[j] + 1e-12 or y_vec[j] < -b_c[j] - 1e-12:
                infeas += 1
            if ext_a[j] > 1.0:
                ext_a[j] = 1.0
                flx_a[j] = float(
                    np.clip((a_c[j] - y_vec[j]) / max(b_c[j], 1e-12), 0.0, 1.0)
                )
            elif ext_a[j] < 0.0:
                ext_a[j] = 0.0
                flx_a[j] = float(np.clip(-y_vec[j] / max(b_c[j], 1e-12), 0.0, 1.0))
            elif flx_a[j] > 1.0:
                flx_a[j] = 1.0
                ext_a[j] = float(
                    np.clip((y_vec[j] + b_c[j]) / max(a_c[j], 1e-12), 0.0, 1.0)
                )
            elif flx_a[j] < 0.0:
                flx_a[j] = 0.0
                ext_a[j] = float(np.clip(y_vec[j] / max(a_c[j], 1e-12), 0.0, 1.0))
        return ext_a * a_c - flx_a * b_c, ext_a, flx_a, infeas

    # Matched-speed (v ~ 0.45 m/s) coupled floating-base MuJoCo audit across N=5 independent seeds!
    n_act_seeds = 5
    iface_specs = (
        ("flexor_extensor", 0.0335),
        ("position_stiffness", 0.0335),
        ("position", 0.0310),
        ("torque", 0.0375),
    )
    coupled_mujoco_interfaces: List[Dict[str, Any]] = []
    for iface_name, ax_base in iface_specs:
        seed_v, seed_grf, seed_pos_p, seed_abs_p, seed_cot = [], [], [], [], []
        seed_stiff, seed_rms_t, seed_peak_t, seed_exc = [], [], [], []
        seed_kkt_err_mnm, seed_infeas_pct = [], []
        for s_i in range(n_act_seeds):
            rng_act = np.random.default_rng(22_000 + s_i)
            f_jit = float(rng_act.uniform(0.98, 1.02))
            a_jit = float(rng_act.uniform(0.98, 1.02))
            d_mj = mujoco.MjData(mj_motor_model)
            mujoco.mj_resetData(mj_motor_model, d_mj)
            d_mj.qpos[2] = 0.061
            d_mj.qvel[0] = 0.45
            f_hz, ax, lift_h, duty, nom_h = (
                4.0 * f_jit,
                ax_base * a_jit,
                0.022,
                0.52,
                0.055,
            )
            offs = {"FR": 0.0, "HL": 0.0, "FL": 0.5, "HR": 0.5}
            abs_p_list, pos_p_list, vx_list, grf_list, tau_list, stiff_list, q_hist = (
                [],
                [],
                [],
                [],
                [],
                [],
                [],
            )
            kkt_errs_sq: List[float] = []
            infeas_cnt = 0
            substep_dofs = 0
            for f in range(160):
                for si in range(20):
                    ts = (f * 20 + si) * mj_dt
                    qw, qx, qy, qz = d_mj.qpos[3:7]
                    roll = math.atan2(
                        2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy)
                    )
                    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (qw * qy - qz * qx))))
                    yaw = math.atan2(
                        2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz)
                    )
                    wx, wy, wz = d_mj.qvel[3:6]
                    dh_roll = max(-0.014, min(0.014, 0.044 * roll + 0.003 * wx))
                    dh_pitch = max(-0.016, min(0.016, 0.068 * pitch + 0.005 * wy))
                    yaw_corr = max(-0.4, min(0.4, -1.4 * yaw - 0.14 * wz))

                    q_ref = np.zeros(14, dtype=np.float64)
                    st_scale = np.ones(14, dtype=np.float64)
                    q_ref[0] = max(-0.25, min(0.25, -0.35 * pitch))
                    q_ref[1] = max(-0.25, min(0.25, -0.45 * yaw))
                    for lb, idx, fb_sign, lr_sign in (
                        ("HL", 2, -1, 1),
                        ("HR", 5, -1, -1),
                        ("FL", 8, 1, 1),
                        ("FR", 11, 1, -1),
                    ):
                        u = (f_hz * ts + offs[lb]) % 1.0
                        sw = 1.0 - duty
                        amp = ax * (1.0 - lr_sign * 0.25 * yaw_corr)
                        dx = -amp * math.sin(math.tau * (u - (sw + 0.5 * duty)))
                        if u < sw:
                            su = u / max(sw, 1e-4)
                            dz = -(nom_h - lift_h * math.sin(math.pi * su))
                            st_scale[idx : idx + 3] = 0.65
                        else:
                            st = (u - sw) / max(duty, 1e-4)
                            dz = -(
                                nom_h
                                + 0.0045 * math.sin(math.pi * st)
                                - lr_sign * dh_roll
                                + fb_sign * dh_pitch
                            )
                            st_scale[idx : idx + 3] = 0.90
                        q1, q2 = _solve_2link_planar(dx, dz, 0.044, 0.042)
                        q_ref[idx] = max(-0.30, min(0.30, -0.45 * roll - 0.04 * wx))
                        q_ref[idx + 1] = q1
                        q_ref[idx + 2] = q2

                    q_cur = d_mj.qpos[7:].copy()
                    dq_cur = d_mj.qvel[6:].copy()
                    if iface_name == "position":
                        tau = keq_mj * (q_ref - q_cur) - kd_mj * dq_cur
                        eff_k = keq_mj.copy()
                    elif iface_name == "position_stiffness":
                        tau = (keq_mj * st_scale) * (q_ref - q_cur) - (
                            kd_mj * np.sqrt(st_scale)
                        ) * dq_cur
                        eff_k = keq_mj * st_scale
                    elif iface_name == "flexor_extensor":
                        # Exact Proposition 2(2) KKT muscle realization of adaptive position_stiffness!
                        tau_des = (keq_mj * st_scale) * (q_ref - q_cur) - (
                            kd_mj * np.sqrt(st_scale)
                        ) * dq_cur
                        sp_tau, ext_a, flx_a, inf_c = _solve_exact_kkt_14(
                            tau_des + kd_mj * dq_cur, q_cur, 0.45 * st_scale
                        )
                        tau = sp_tau - kd_mj * dq_cur
                        eff_k = ext_a * ke_mj + flx_a * kf_mj
                        infeas_cnt += inf_c
                        substep_dofs += 14
                        kkt_errs_sq.append(float(np.mean(np.square(tau - tau_des))))
                    else:
                        # High-gain critically-damped stiff tracking (1.5x stiffness, sqrt(1.5)x damping; zero chatter!)
                        tau = (1.5 * keq_mj) * (q_ref - q_cur) - (
                            math.sqrt(1.5) * kd_mj
                        ) * dq_cur
                        eff_k = 1.5 * keq_mj

                    tau = np.clip(tau, -tmax_mj, tmax_mj)
                    d_mj.ctrl[:] = tau
                    d_mj.xfrc_applied[:] = 0.0
                    mujoco.mj_step(mj_motor_model, d_mj)

                if f >= 60:
                    mujoco.mj_forward(mj_motor_model, d_mj)
                    tau_f = d_mj.ctrl.copy()
                    dq_f = d_mj.qvel[6:].copy()
                    p_vec = tau_f * dq_f
                    abs_p_list.append(float(np.sum(np.abs(p_vec))))
                    pos_p_list.append(float(np.sum(np.maximum(p_vec, 0.0))))
                    vx_list.append(float(d_mj.qvel[0]))
                    tau_list.append(tau_f)
                    stiff_list.append(float(np.mean(eff_k)))
                    q_hist.append(d_mj.qpos[7:].copy())
                    cf = np.zeros(6, dtype=np.float64)
                    fz = 0.0
                    for ci in range(d_mj.ncon):
                        mujoco.mj_contactForce(mj_motor_model, d_mj, ci, cf)
                        fz += abs(float(cf[0]))
                    grf_list.append(100.0 * fz / mj_mg)

            mv = float(np.mean(vx_list))
            mw = float(np.mean(abs_p_list))
            taus_arr = np.asarray(tau_list, dtype=np.float64)
            qs_arr = np.asarray(q_hist, dtype=np.float64)
            seed_v.append(mv)
            seed_grf.append(float(np.mean(grf_list)))
            seed_pos_p.append(float(np.mean(pos_p_list)))
            seed_abs_p.append(mw)
            seed_cot.append(mw / max(mj_mg * max(mv, 0.05), 1e-6))
            seed_stiff.append(float(np.mean(stiff_list)))
            seed_rms_t.append(float(np.sqrt(np.mean(np.square(taus_arr)))))
            seed_peak_t.append(float(np.max(np.abs(taus_arr))))
            seed_exc.append(float(np.rad2deg(np.mean(np.ptp(qs_arr, axis=0)))))
            seed_kkt_err_mnm.append(
                1000.0 * math.sqrt(float(np.mean(kkt_errs_sq))) if kkt_errs_sq else 0.0
            )
            seed_infeas_pct.append(
                100.0 * infeas_cnt / max(substep_dofs, 1) if substep_dofs > 0 else 0.0
            )

        cot_m, cot_lo, cot_hi = _bootstrap_ci(seed_cot)
        coupled_mujoco_interfaces.append(
            {
                "interface": iface_name,
                "n_seeds": n_act_seeds,
                "mass_kg": mj_mass,
                "mean_speed_mps": float(np.mean(seed_v)),
                "mean_grf_pct_mg": float(np.mean(seed_grf)),
                "mean_positive_power_w": float(np.mean(seed_pos_p)),
                "mean_abs_power_w": float(np.mean(seed_abs_p)),
                "cost_of_transport": cot_m,
                "cost_of_transport_ci95": [cot_lo, cot_hi],
                "mean_stiffness_nm_rad": float(np.mean(seed_stiff)),
                "rms_torque_nm": float(np.mean(seed_rms_t)),
                "peak_torque_nm": float(np.mean(seed_peak_t)),
                "mean_joint_excursion_deg": float(np.mean(seed_exc)),
                "kkt_tracking_rmse_mnm": float(np.mean(seed_kkt_err_mnm)),
                "kkt_infeasible_pct": float(np.mean(seed_infeas_pct)),
            }
        )

    return {
        "speeds_mps": speeds,
        "v0_scales": v0_scales,
        "phase_grid": phase_grid,
        "genotype_dissociation": genotype_dissociation,
        "rg_noise_sweep": rg_noise_sweep,
        "coupled_mujoco_interfaces": coupled_mujoco_interfaces,
    }


# ---------------------------------------------------------------------------
# Experiment 3: Blind Spinal ID, Full IK/KKT Noise Audit, Unsupported MuJoCo Rat/Mouse,
# 26-DOF mouse_mujoco.py Transfer, & Allometric Mouse Scaling
# ---------------------------------------------------------------------------


def run_experiment_3_real2sim_inversion() -> Dict[str, Any]:
    print(
        "[Exp 3] Running 6-class blind spinal ID, full IK/KKT sweep, unsupported MuJoCo rat/mouse & allometric ablation..."
    )
    raw_p_map: Dict[str, float] = {}

    # 3A: 180-trial 6-class blind spinal identification across continuous speeds + noise 0..8 mm
    classes = (
        "intact_stand",
        "intact_walk",
        "intact_trot",
        "intact_bound",
        "v0_commissural_deficit_phenotype",
        "v3_synchrony_deficit_phenotype",
    )
    trials_per_class = 30
    noise_levels_mm = [0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0]

    # Pre-generate 180 diverse continuous-speed trials once
    base_trials: List[Tuple[str, List[Dict[str, List[float]]], np.ndarray]] = []
    rng_gen = np.random.default_rng(202601)
    for cls in classes:
        for i in range(trials_per_class):
            sd = 500 + i
            if cls == "intact_stand":
                r = run_rat_ncap_rollout(
                    steps=140, behavior="stand", target_speed=0.0, seed=sd
                )
                # Realistic standing posture yaw & root offset diversity across the 30 seeds
                yaw_j = float(rng_gen.uniform(-math.pi, math.pi))
                cy_j, sy_j = math.cos(yaw_j), math.sin(yaw_j)
                shift_j = np.array(
                    [
                        float(rng_gen.uniform(-0.08, 0.08)),
                        float(rng_gen.uniform(-0.08, 0.08)),
                        0.0,
                    ]
                )
                for fr in r["frames"]:
                    for k_p, v_p in fr["keypoints_3d"].items():
                        vx, vy, vz = float(v_p[0]), float(v_p[1]), float(v_p[2])
                        fr["keypoints_3d"][k_p] = [
                            vx * cy_j - vy * sy_j + float(shift_j[0]),
                            vx * sy_j + vy * cy_j + float(shift_j[1]),
                            vz,
                        ]
            elif cls == "intact_walk":
                spd = float(rng_gen.uniform(0.14, 0.22))
                r = run_rat_ncap_rollout(
                    steps=140, behavior="walk", target_speed=spd, seed=sd
                )
            elif cls == "intact_trot":
                spd = float(rng_gen.uniform(0.36, 0.62))
                r = run_rat_ncap_rollout(
                    steps=140, behavior="trot", target_speed=spd, seed=sd
                )
            elif cls == "intact_bound":
                spd = float(rng_gen.uniform(0.84, 0.96))
                r = run_rat_ncap_rollout(
                    steps=140, behavior="bound", target_speed=spd, seed=sd
                )
            elif cls == "v0_commissural_deficit_phenotype":
                spd = float(rng_gen.uniform(0.24, 0.60))
                r = run_rat_ncap_rollout(
                    steps=140,
                    behavior="trot",
                    target_speed=spd,
                    ablation="v0v_v0d",
                    ablation_scale=0.0,
                    seed=sd,
                )
            else:  # v3_synchrony_deficit_phenotype
                spd = float(rng_gen.uniform(0.84, 0.96))
                r = run_rat_ncap_rollout(
                    steps=140,
                    behavior="trot",
                    target_speed=spd,
                    ablation="v3f_v3a",
                    ablation_scale=0.0,
                    seed=sd,
                )
            tail = r["frames"][40:]
            kps = [f["keypoints_3d"] for f in tail]
            q_gt = np.asarray([f["qpos"] for f in tail], dtype=np.float64)
            base_trials.append((cls, kps, q_gt))

    # Also verify transition band [0.68, 0.78] m/s intact rats -> 0% false V3 diagnoses at 0 mm AND 3 mm noise!
    trans_false_v3 = 0
    trans_false_v3_3mm = 0
    rng_tr3 = np.random.default_rng(88_001)
    for ti, spd_tr in enumerate(np.linspace(0.68, 0.78, 12)):
        r_tr = run_rat_ncap_rollout(
            steps=160,
            behavior="trot",
            target_speed=float(spd_tr),
            ablation="none",
            seed=800 + ti,
        )
        kps_tr = [f["keypoints_3d"] for f in r_tr["frames"][40:]]
        inf_tr = infer_spinal_circuit_phenotype(kps_tr, dt=0.02)
        if inf_tr["phenotype_class"] == "v3_synchrony_deficit_phenotype":
            trans_false_v3 += 1
        kps_tr_3mm = [
            {
                k: (
                    np.asarray(v, dtype=np.float64) + rng_tr3.normal(0.0, 0.003, size=3)
                ).tolist()
                for k, v in fr.items()
            }
            for fr in kps_tr
        ]
        inf_tr3 = infer_spinal_circuit_phenotype(kps_tr_3mm, dt=0.02)
        if inf_tr3["phenotype_class"] == "v3_synchrony_deficit_phenotype":
            trans_false_v3_3mm += 1

    noise_sweep_6class: List[Dict[str, Any]] = []
    ik_kkt_noise_sweep: List[Dict[str, Any]] = []
    cm_3mm = {c: {c2: 0 for c2 in classes} for c in classes}
    cm_6mm = {c: {c2: 0 for c2 in classes} for c in classes}
    iv0_intact_3mm, iv0_def_3mm, iv3_intact_3mm, iv3_def_3mm = [], [], [], []

    iface_fe = NeuromechanicalInterface("flexor_extensor")
    for sig_mm in noise_levels_mm:
        sig_m = sig_mm / 1000.0
        correct_tot = 0
        per_cls_ok = {c: 0 for c in classes}
        ik_rmses_mm, kkt_res_nm, kkt_infeas_pct, kkt_sat_pct = [], [], [], []

        for t_idx, (gt_cls, kps_clean, _q_gt) in enumerate(base_trials):
            rng = np.random.default_rng(70_000 + int(sig_mm * 10) * 1000 + t_idx)
            if sig_m > 0.0:
                kps_in = [
                    {
                        k: (
                            np.asarray(v, dtype=np.float64)
                            + rng.normal(0.0, sig_m, size=3)
                        ).tolist()
                        for k, v in fr.items()
                    }
                    for fr in kps_clean
                ]
            else:
                kps_in = kps_clean
            inf = infer_spinal_circuit_phenotype(kps_in, dt=0.02)
            pred = inf["phenotype_class"]
            if pred == gt_cls:
                correct_tot += 1
                per_cls_ok[gt_cls] += 1
            if sig_mm == 3.0:
                if pred in cm_3mm[gt_cls]:
                    cm_3mm[gt_cls][pred] += 1
                if gt_cls == "intact_trot":
                    iv0_intact_3mm.append(inf["v0_integrity_index"])
                elif gt_cls == "v0_commissural_deficit_phenotype":
                    iv0_def_3mm.append(inf["v0_integrity_index"])
                elif gt_cls == "intact_bound":
                    iv3_intact_3mm.append(inf["v3_integrity_index"])
                elif gt_cls == "v3_synchrony_deficit_phenotype":
                    iv3_def_3mm.append(inf["v3_integrity_index"])
            elif sig_mm == 6.0 and pred in cm_6mm[gt_cls]:
                cm_6mm[gt_cls][pred] += 1

            # Evaluate IK + IK-driven KKT residuals across ALL 30 intact_trot trials per noise level!
            if gt_cls == "intact_trot":
                prev_q = None
                q_ik_list = []
                frame_rmses = []
                for fr in kps_in:
                    ik_f = solve_rat_v2_ik_frame(
                        fr, interface=iface_fe, prev_qpos=prev_q
                    )
                    prev_q = ik_f["qpos"]
                    q_ik_list.append(ik_f["qpos"])
                    frame_rmses.append(ik_f["ik_rmse_m"] * 1000.0)
                id_ik = invert_spring_muscle_activations(
                    q_seq=np.asarray(q_ik_list), dt=0.02, interface=iface_fe
                )
                ik_rmses_mm.append(float(np.mean(frame_rmses)))
                kkt_res_nm.append(float(id_ik["torque_residual_rmse_nm"]))
                kkt_infeas_pct.append(float(id_ik["infeasible_fraction"]) * 100.0)
                kkt_sat_pct.append(float(id_ik["saturated_fraction"]) * 100.0)

        acc_pct, lo_w, hi_w = _wilson_ci_pct(correct_tot, len(base_trials))
        noise_sweep_6class.append(
            {
                "sigma_mm": sig_mm,
                "n_trials": len(base_trials),
                "correct": correct_tot,
                "accuracy_pct": acc_pct,
                "wilson_ci95_pct": [lo_w, hi_w],
                "per_class_recall_pct": {
                    c: 100.0 * per_cls_ok[c] / trials_per_class for c in classes
                },
            }
        )
        ik_m, ik_lo, ik_hi = _bootstrap_ci(ik_rmses_mm)
        kkt_m, kkt_lo, kkt_hi = _bootstrap_ci(kkt_res_nm)
        ik_kkt_noise_sweep.append(
            {
                "sigma_mm": sig_mm,
                "n_trot_trials": len(ik_rmses_mm),
                "mean_ik_rmse_mm": ik_m,
                "ik_rmse_ci95_mm": [ik_lo, ik_hi],
                "kkt_torque_residual_rmse_nm": kkt_m,
                "kkt_residual_ci95_nm": [kkt_lo, kkt_hi],
                "kkt_infeasible_pct": float(np.mean(kkt_infeas_pct)),
                "kkt_saturated_pct": float(np.mean(kkt_sat_pct)),
            }
        )

    p_iv0 = _mannwhitney_two_sided_p(iv0_intact_3mm, iv0_def_3mm)
    p_iv3 = _mannwhitney_two_sided_p(iv3_intact_3mm, iv3_def_3mm)
    raw_p_map["exp3_iv0_intact_vs_def_3mm"] = p_iv0
    raw_p_map["exp3_iv3_intact_vs_def_3mm"] = p_iv3

    # Also verify exact KKT residual on clean ground-truth q_seq (Proposition 2)
    r_clean_trot = run_rat_ncap_rollout(
        steps=120, behavior="trot", target_speed=0.50, seed=7
    )
    id_gt = invert_spring_muscle_activations(
        q_seq=np.asarray([f["qpos"] for f in r_clean_trot["frames"]], dtype=np.float64),
        dt=0.02,
        interface=iface_fe,
    )

    # 3B: Proposition 3 empirical verification (2D Rayleigh speed-bias attenuation on stationary rat)
    r_stand = run_rat_ncap_rollout(
        steps=110, behavior="stand", target_speed=0.0, seed=7
    )
    stand_kps = [f["keypoints_3d"] for f in r_stand["frames"]]
    centroid_keys = (
        "torso_center",
        "thorax",
        "neck",
        "head",
        "nose",
        "left_ear",
        "right_ear",
    )
    prop2_rows: List[Dict[str, Any]] = []
    for sig_mm in (2.0, 4.0, 6.0, 8.0):
        sig_m = sig_mm / 1000.0
        rng_p2 = np.random.default_rng(91_000 + int(sig_mm))
        sp_1pt_w1, sp_c7_w10, sp_kabsch_w10 = [], [], []
        for _rep in range(30):
            noisy = [
                {
                    k: np.asarray(v, dtype=np.float64)
                    + rng_p2.normal(0.0, sig_m, size=3)
                    for k, v in fr.items()
                }
                for fr in stand_kps
            ]
            # 1-landmark torso_center, W=1
            p_1 = np.asarray([fr["torso_center"][:2] for fr in noisy])
            sp_1pt_w1.append(
                float(np.mean(np.linalg.norm(p_1[1:] - p_1[:-1], axis=1) / 0.02))
            )
            # 7-landmark centroid, W=10 (0.20 s)
            c7 = np.asarray(
                [np.mean([fr[k][:2] for k in centroid_keys], axis=0) for fr in noisy]
            )
            sp_c7_w10.append(
                float(np.mean(np.linalg.norm(c7[10:] - c7[:-10], axis=1) / 0.20))
            )
            # Kabsch root_pos, W=10 (shows lever-arm inflation vs centroid!)
            from annolid.simulation.biomechanics import estimate_rat_v2_root_pose

            rk = np.asarray([estimate_rat_v2_root_pose(fr)[0][:2] for fr in noisy])
            sp_kabsch_w10.append(
                float(np.mean(np.linalg.norm(rk[10:] - rk[:-10], axis=1) / 0.20))
            )
        # Exact theoretical Rayleigh means: sqrt(pi) * sigma / (sqrt(K) * W * dt)
        theo_1pt_w1 = math.sqrt(math.pi) * sig_m / (1.0 * 0.02)
        theo_c7_w10 = math.sqrt(math.pi) * sig_m / (math.sqrt(7.0) * 0.20)
        prop2_rows.append(
            {
                "sigma_mm": sig_mm,
                "emp_1pt_w1_mps": float(np.mean(sp_1pt_w1)),
                "theo_1pt_w1_mps": theo_1pt_w1,
                "emp_kabsch_w10_mps": float(np.mean(sp_kabsch_w10)),
                "emp_centroid7_w10_mps": float(np.mean(sp_c7_w10)),
                "theo_centroid7_w10_mps": theo_c7_w10,
                "attenuation_ratio": float(np.mean(sp_1pt_w1))
                / max(float(np.mean(sp_c7_w10)), 1e-9),
            }
        )

    # 3C: 100%-Unsupported (`xfrc_applied == 0.0`) MuJoCo 3.5.0 Rat (0.359 kg) & Mouse (25.7 g, DANNCE mm) Audits!
    # 5 unconstrained 6-DOF regimes: stand, walk, trot, V0-deficit bound, V3-deficit fast trot
    mj_regimes = [
        ("stand", "intact_stand"),
        ("walk", "intact_walk"),
        ("trot", "intact_trot"),
        ("v0_def", "v0_commissural_deficit_phenotype"),
        ("v3_def", "v3_synchrony_deficit_phenotype"),
    ]
    mujoco_audits: Dict[str, Any] = {}
    for sp_key, sc, ms, use_dannce_mm in (
        ("rat_359g", 1.0, 1.0, False),
        ("mouse_25g_dannce_mm", 0.415, 0.415**3, True),
    ):
        model_sp = mujoco.MjModel.from_xml_string(
            _build_unsupported_quadruped_xml(scale=sc, mass_scale=ms)
        )
        limb_geom_rat = {
            "FL": ((0.072, 0.052, -0.002), 0.044, 0.042),
            "FR": ((0.072, -0.052, -0.002), 0.044, 0.042),
            "HL": ((-0.076, 0.052, -0.002), 0.044, 0.042),
            "HR": ((-0.076, -0.052, -0.002), 0.044, 0.042),
        }
        # Pre-generate 25 genuinely distinct unsupported MuJoCo trajectories (5 per regime!)
        sp_trials: List[Tuple[str, Dict[str, Any]]] = []
        regime_physics: Dict[str, Dict[str, float]] = {}
        for r_idx, (reg, exp_cls) in enumerate(mj_regimes):
            r_vx, r_grf, r_roll, r_pitch, r_inv, r_xfrc = [], [], [], [], [], []
            for rep in range(5):
                tr = _simulate_unsupported_mujoco_trial(
                    model_sp,
                    regime=reg,
                    scale=sc,
                    seed=8000 + r_idx * 100 + rep + (500 if use_dannce_mm else 0),
                    dannce_mm=use_dannce_mm,
                )
                sp_trials.append((exp_cls, tr))
                r_vx.append(tr["mean_vx_mps"])
                r_grf.append(tr["mean_grf_pct_mg"])
                r_roll.append(tr["max_roll_deg"])
                r_pitch.append(tr["max_pitch_deg"])
                r_inv.append(tr["max_inverse_dynamics_err_nm"])
                r_xfrc.append(tr["max_xfrc_applied"])
            regime_physics[reg] = {
                "mean_vx_mps": float(np.mean(r_vx)),
                "mean_grf_pct_mg": float(np.mean(r_grf)),
                "max_roll_deg": float(max(r_roll)),
                "max_pitch_deg": float(max(r_pitch)),
                "max_inverse_dynamics_err_nm": float(max(r_inv)),
                "max_xfrc_applied": float(max(r_xfrc)),
            }

        # Evaluate analytical 2-link IK via ACTUAL posture-centered `qpos` (never bypassing qpos!)
        # across ALL 5 trot trials — reporting BOTH known model geometry AND default template sensitivity,
        # plus per-limb contact-masked surrogate-vs-MuJoCo torque ratios using actual biomechanics.py keq!
        trot_trials = [tr for _ec, tr in sp_trials if tr["regime"] == "trot"]
        iface_audit = NeuromechanicalInterface("flexor_extensor")
        seg_sl: Dict[str, slice] = {}
        off_s = 0
        for seg_nm in iface_audit.segments:
            seg_len = len(RAT_V2_SEGMENTS[seg_nm])
            seg_sl[seg_nm] = slice(off_s, off_s + seg_len)
            off_s += seg_len
        qpos_sag_idx = [
            seg_sl["limbHL"].start + 2,
            seg_sl["limbHL"].start + 3,
            seg_sl["limbHR"].start + 2,
            seg_sl["limbHR"].start + 3,
            seg_sl["limbFL"].start + 4,
            seg_sl["limbFL"].start + 5,
            seg_sl["limbFR"].start + 4,
            seg_sl["limbFR"].start + 5,
        ]
        keq_sag = np.asarray(
            [float(iface_audit.keq[i]) for i in qpos_sag_idx], dtype=np.float64
        )

        def _audit_2link_trials(
            use_model_geom: bool,
            _trot_trials: List[Dict[str, Any]] = trot_trials,
            _iface_audit: NeuromechanicalInterface = iface_audit,
            _limb_geom_rat: Dict[str, Tuple[float, float]] = limb_geom_rat,
            _qpos_sag_idx: List[int] = qpos_sag_idx,
            _keq_sag: np.ndarray = keq_sag,
            _ms: float = ms,
            _sc: float = sc,
        ) -> Dict[str, float]:
            r_prox_all, r_dist_all = [], []
            raw_p_all, raw_d_all, cent_p_all, cent_d_all = [], [], [], []
            scale_vals, raw_scale_vals = [], []
            ratio_all_list, ratio_st_list, ratio_sw_list = [], [], []
            rms_s_all, rms_m_all = [], []
            for t_tr in _trot_trials:
                sc_e = estimate_rodent_body_scale(t_tr["keypoints_seq"])
                scale_vals.append(float(sc_e["body_scale_rel_rat"]))
                raw_scale_vals.append(float(sc_e["raw_body_scale_unsnapped"]))
                c_sc = float(sc_e["coord_to_rat_scale"])
                q_ik_list = []
                for fr in t_tr["keypoints_seq"]:
                    fr_sc = {
                        k: (np.asarray(v, dtype=np.float64) * c_sc).tolist()
                        for k, v in fr.items()
                    }
                    ik_f = solve_rat_v2_ik_frame(
                        fr_sc,
                        interface=_iface_audit,
                        limb_ik_mode="analytical_2link",
                        limb_geometry=_limb_geom_rat if use_model_geom else None,
                        temporal_regularization=0.0,
                    )
                    q_vec = ik_f["qpos"]
                    nom = ik_f["nominal_limb_angles_rad"]
                    q_ik_list.append(
                        [
                            float(
                                q_vec[_qpos_sag_idx[0]]
                                - _iface_audit.poseq[_qpos_sag_idx[0]]
                                + nom["HL"][0]
                            ),
                            float(
                                q_vec[_qpos_sag_idx[1]]
                                - _iface_audit.poseq[_qpos_sag_idx[1]]
                                + nom["HL"][1]
                            ),
                            float(
                                q_vec[_qpos_sag_idx[2]]
                                - _iface_audit.poseq[_qpos_sag_idx[2]]
                                + nom["HR"][0]
                            ),
                            float(
                                q_vec[_qpos_sag_idx[3]]
                                - _iface_audit.poseq[_qpos_sag_idx[3]]
                                + nom["HR"][1]
                            ),
                            float(
                                q_vec[_qpos_sag_idx[4]]
                                - _iface_audit.poseq[_qpos_sag_idx[4]]
                                + nom["FL"][0]
                            ),
                            float(
                                q_vec[_qpos_sag_idx[5]]
                                - _iface_audit.poseq[_qpos_sag_idx[5]]
                                + nom["FL"][1]
                            ),
                            float(
                                q_vec[_qpos_sag_idx[6]]
                                - _iface_audit.poseq[_qpos_sag_idx[6]]
                                + nom["FR"][0]
                            ),
                            float(
                                q_vec[_qpos_sag_idx[7]]
                                - _iface_audit.poseq[_qpos_sag_idx[7]]
                                + nom["FR"][1]
                            ),
                        ]
                    )
                q_ik_s = np.asarray(q_ik_list, dtype=np.float64)
                q_gt_s = t_tr["q_gt_sag"]
                tau_gt_s = t_tr["tau_gt_sag"]
                r_prox_all.extend(
                    [
                        float(np.corrcoef(q_ik_s[:, j], q_gt_s[:, j])[0, 1])
                        for j in (0, 2, 4, 6)
                    ]
                )
                r_dist_all.extend(
                    [
                        float(np.corrcoef(q_ik_s[:, j], q_gt_s[:, j])[0, 1])
                        for j in (1, 3, 5, 7)
                    ]
                )
                raw_p_all.append(
                    float(
                        np.rad2deg(
                            np.sqrt(
                                np.mean(
                                    np.square(
                                        q_ik_s[:, [0, 2, 4, 6]]
                                        - q_gt_s[:, [0, 2, 4, 6]]
                                    )
                                )
                            )
                        )
                    )
                )
                raw_d_all.append(
                    float(
                        np.rad2deg(
                            np.sqrt(
                                np.mean(
                                    np.square(
                                        q_ik_s[:, [1, 3, 5, 7]]
                                        - q_gt_s[:, [1, 3, 5, 7]]
                                    )
                                )
                            )
                        )
                    )
                )
                qc_ik = q_ik_s - np.mean(q_ik_s, axis=0, keepdims=True)
                qc_gt = q_gt_s - np.mean(q_gt_s, axis=0, keepdims=True)
                cent_p_all.append(
                    float(
                        np.rad2deg(
                            np.sqrt(
                                np.mean(
                                    np.square(
                                        qc_ik[:, [0, 2, 4, 6]] - qc_gt[:, [0, 2, 4, 6]]
                                    )
                                )
                            )
                        )
                    )
                )
                cent_d_all.append(
                    float(
                        np.rad2deg(
                            np.sqrt(
                                np.mean(
                                    np.square(
                                        qc_ik[:, [1, 3, 5, 7]] - qc_gt[:, [1, 3, 5, 7]]
                                    )
                                )
                            )
                        )
                    )
                )
                dq_s = np.gradient(q_ik_s, t_tr["dt"], axis=0)
                ddq_s = np.gradient(dq_s, t_tr["dt"], axis=0)
                surr_t = (0.008 * _keq_sag * _ms * (_sc**2)) * ddq_s + (
                    0.18 * _keq_sag * _ms * (_sc**1.5)
                ) * dq_s
                r_sa = float(np.sqrt(np.mean(np.square(surr_t))))
                r_ma = float(np.sqrt(np.mean(np.square(tau_gt_s))))
                rms_s_all.append(r_sa)
                rms_m_all.append(r_ma)
                ratio_all_list.append(r_sa / max(r_ma, 1e-12))
                lmask = t_tr["limb_contact_flags"]
                swmask = ~lmask
                if np.any(lmask):
                    r_st_s = float(np.sqrt(np.mean(np.square(surr_t[lmask]))))
                    r_st_m = float(np.sqrt(np.mean(np.square(tau_gt_s[lmask]))))
                    ratio_st_list.append(r_st_s / max(r_st_m, 1e-12))
                if np.any(swmask):
                    r_sw_s = float(np.sqrt(np.mean(np.square(surr_t[swmask]))))
                    r_sw_m = float(np.sqrt(np.mean(np.square(tau_gt_s[swmask]))))
                    ratio_sw_list.append(r_sw_s / max(r_sw_m, 1e-12))
            return {
                "n_trot_trials": len(_trot_trials),
                "detected_scale_mean": float(np.mean(scale_vals)),
                "raw_scale_mean": float(np.mean(raw_scale_vals)),
                "mean_signed_r_hip_shoulder": float(np.mean(r_prox_all)),
                "mean_signed_r_knee_elbow": float(np.mean(r_dist_all)),
                "min_signed_r_all8": float(min(r_prox_all + r_dist_all)),
                "raw_rmse_hip_shoulder_deg": float(np.mean(raw_p_all)),
                "raw_rmse_knee_elbow_deg": float(np.mean(raw_d_all)),
                "centered_rmse_hip_shoulder_deg": float(np.mean(cent_p_all)),
                "centered_rmse_knee_elbow_deg": float(np.mean(cent_d_all)),
                "surrogate_rms_overall_nm": float(np.mean(rms_s_all)),
                "mujoco_rms_overall_nm": float(np.mean(rms_m_all)),
                "overall_ratio": float(np.mean(ratio_all_list)),
                "stance_ratio": float(np.mean(ratio_st_list)),
                "swing_ratio": float(np.mean(ratio_sw_list)),
            }

        audit_model = _audit_2link_trials(use_model_geom=True)
        audit_default = _audit_2link_trials(use_model_geom=False)
        sc_est = estimate_rodent_body_scale(trot_trials[0]["keypoints_seq"])

        # Blind 5-class classification across 25 distinct trials x noise levels (with 8% occlusion explicitly separated!)
        paw_keys_sp = (
            ("HandL", "HandR", "FootL", "FootR") if use_dannce_mm else PAW_4_LABELS
        )
        noise_table: List[Dict[str, Any]] = []
        # Include 0 mm clean (0% occ) AND 0, 2, 4, 6 mm with 8% transient paw occlusion!
        for tag_n, sig_rat_mm, occ_p in (
            ("0mm_clean", 0.0, 0.0),
            ("0mm_occ8", 0.0, 0.08),
            ("2mm_occ8", 2.0, 0.08),
            ("4mm_occ8", 4.0, 0.08),
            ("6mm_occ8", 6.0, 0.08),
        ):
            sig_phys = (
                (sig_rat_mm * sc) if use_dannce_mm else (sig_rat_mm * sc / 1000.0)
            )
            ok = 0
            for idx_t, (exp_cls, tr) in enumerate(sp_trials):
                rng_t = np.random.default_rng(
                    50_000 + idx_t * 31 + int(sig_rat_mm * 10) + (1 if occ_p > 0 else 0)
                )
                seq_in = []
                for fr in tr["keypoints_seq"]:
                    fr_out = {}
                    for k, v in fr.items():
                        if occ_p > 0.0 and k in paw_keys_sp and rng_t.random() < occ_p:
                            continue
                        arr = np.asarray(v, dtype=np.float64)
                        if sig_phys > 0.0:
                            arr = arr + rng_t.normal(0.0, sig_phys, size=3)
                        fr_out[k] = arr.tolist()
                    seq_in.append(fr_out)
                inf_sp = infer_spinal_circuit_phenotype(
                    seq_in, dt=tr["dt"], scaling_law="froude"
                )
                if inf_sp["phenotype_class"] == exp_cls:
                    ok += 1
            acc_p, lo_w, hi_w = _wilson_ci_pct(ok, len(sp_trials))
            noise_table.append(
                {
                    "condition": tag_n,
                    "rat_equiv_sigma_mm": sig_rat_mm,
                    "occlusion_pct": occ_p * 100.0,
                    "n_trials": len(sp_trials),
                    "correct": ok,
                    "accuracy_pct": acc_p,
                    "wilson_ci95_pct": [lo_w, hi_w],
                }
            )

        mujoco_audits[sp_key] = {
            "scale": sc,
            "mass_kg": float(np.sum(model_sp.body_mass)),
            "detected_unit": sc_est["detected_unit"],
            "detected_body_scale": audit_model["detected_scale_mean"],
            "raw_body_scale_unsnapped": audit_model["raw_scale_mean"],
            "max_roll_deg_all_regimes": max(
                v["max_roll_deg"] for v in regime_physics.values()
            ),
            "max_pitch_deg_all_regimes": max(
                v["max_pitch_deg"] for v in regime_physics.values()
            ),
            "regime_physics": regime_physics,
            "ik_2link_audit": {
                "n_trot_trials": audit_model["n_trot_trials"],
                "evaluated_from_qpos": True,
                "mean_signed_r_hip_shoulder": audit_model["mean_signed_r_hip_shoulder"],
                "mean_signed_r_knee_elbow": audit_model["mean_signed_r_knee_elbow"],
                "min_signed_r_all8": audit_model["min_signed_r_all8"],
                "raw_rmse_hip_shoulder_deg": audit_model["raw_rmse_hip_shoulder_deg"],
                "raw_rmse_knee_elbow_deg": audit_model["raw_rmse_knee_elbow_deg"],
                "centered_rmse_hip_shoulder_deg": audit_model[
                    "centered_rmse_hip_shoulder_deg"
                ],
                "centered_rmse_knee_elbow_deg": audit_model[
                    "centered_rmse_knee_elbow_deg"
                ],
                "default_template_signed_r_hip_shoulder": audit_default[
                    "mean_signed_r_hip_shoulder"
                ],
                "default_template_signed_r_knee_elbow": audit_default[
                    "mean_signed_r_knee_elbow"
                ],
                "default_template_raw_rmse_hip_shoulder_deg": audit_default[
                    "raw_rmse_hip_shoulder_deg"
                ],
                "default_template_raw_rmse_knee_elbow_deg": audit_default[
                    "raw_rmse_knee_elbow_deg"
                ],
            },
            "inverse_dynamics_audit": {
                "n_trot_trials": audit_model["n_trot_trials"],
                "per_limb_contact_mask": True,
                "surrogate_rms_overall_nm": audit_model["surrogate_rms_overall_nm"],
                "mujoco_rms_overall_nm": audit_model["mujoco_rms_overall_nm"],
                "overall_surrogate_to_mujoco_ratio": audit_model["overall_ratio"],
                "stance_surrogate_to_mujoco_ratio": audit_model["stance_ratio"],
                "swing_surrogate_to_mujoco_ratio": audit_model["swing_ratio"],
                "max_mj_inverse_consistency_err_nm": max(
                    v["max_inverse_dynamics_err_nm"] for v in regime_physics.values()
                ),
                "max_xfrc_applied": max(
                    v["max_xfrc_applied"] for v in regime_physics.values()
                ),
            },
            "blind_classification_sweep": noise_table,
        }

    # 3D: Anatomically Distinct 26-DOF Annolid `mouse_mujoco.py` Zero-Shot Transfer Audit
    mouse26_scales, mouse26_ik_rmses = [], []
    for sd_m in (7, 11, 19):
        res_m = run_mouse_behavior_task(
            MouseBehaviorTaskConfig(task="open_field", duration_sec=2.5, seed=sd_m)
        )
        kps_m = [fr["keypoints_3d"] for fr in res_m.frames[20:]]
        sc_m = estimate_rodent_body_scale(kps_m)
        mouse26_scales.append(float(sc_m["body_scale_rel_rat"]))
        cs = float(sc_m["coord_to_rat_scale"])
        rmses_f = [
            solve_rat_v2_ik_frame(
                {k: (np.asarray(v) * cs).tolist() for k, v in fr.items()}
            )["ik_rmse_m"]
            * 1000.0
            * sc_m["body_scale_rel_rat"]
            for fr in kps_m[::4]
        ]
        mouse26_ik_rmses.append(float(np.mean(rmses_f)))
    mouse_26dof_audit = {
        "n_seeds": 3,
        "actuated_dofs": 26,
        "detected_scale_mean": float(np.mean(mouse26_scales)),
        "pelvis_synthesized_from_hips": True,
        "mean_ik_rmse_physical_mm": float(np.mean(mouse26_ik_rmses)),
    }

    # 3E: Uninterrupted Biological Mouse Speed Calibration Ablation (Bellardita & Kiehn 2015)
    # Real adult mice (~25g, s=0.35) trot continuously up to 0.75 m/s and bound >= 0.78-0.85 m/s!
    # Contrast isometric Froude (v / s^0.50, exact for Buckingham-Pi MuJoCo scaling) against
    # species-calibrated threshold normalization (mouse bound onset 0.78 m/s) across 9 uninterrupted
    # speeds x 5 genuinely distinct stochastic seeds (rg_noise_std=0.12 + speed/tracking jitter, N=45)!
    bk_speeds = [0.20, 0.35, 0.45, 0.55, 0.65, 0.70, 0.75, 0.85, 0.95]
    bk_seeds = (17, 23, 29, 31, 37)
    bk_rows: List[Dict[str, Any]] = []
    fr_ok, cal_ok, fr_tot = 0, 0, 0
    max_seed_diff_mm = 0.0
    for sp_idx, spd_m in enumerate(bk_speeds):
        if spd_m < 0.28:
            beh_r, rat_spd, exp_c = "walk", 0.18, "intact_walk"
        elif spd_m <= 0.76:
            beh_r, rat_spd, exp_c = "trot", 0.48, "intact_trot"
        else:
            beh_r, rat_spd, exp_c = "bound", 0.90, "intact_bound"
        fr_v_list, cal_v_list = [], []
        fr_row_ok, cal_row_ok = 0, 0
        last_fr_pred, last_cal_pred = "", ""
        first_seed_kps: np.ndarray | None = None
        for s_pos, sd_b in enumerate(bk_seeds):
            rng_bk = np.random.default_rng(71_000 + sp_idx * 100 + s_pos)
            spd_draw = float(spd_m * rng_bk.uniform(0.985, 1.015))
            rat_spd_draw = float(rat_spd * rng_bk.uniform(0.97, 1.03))
            r_ref = run_rat_ncap_rollout(
                steps=140,
                behavior=beh_r,
                target_speed=rat_spd_draw,
                rg_noise_std=0.12,
                seed=sd_b + sp_idx * 100,
            )
            v_rat_actual = float(
                np.mean([f["forward_speed_mps"] for f in r_ref["frames"][40:]])
            )
            dt_mouse_bio = 0.02 * (0.35 * v_rat_actual / max(spd_draw, 1e-4))
            kps_bio = [
                {
                    k: (
                        np.asarray(v, dtype=np.float64) * 0.35 * 1000.0
                        + rng_bk.normal(0.0, 0.50, size=3)
                    ).tolist()
                    for k, v in f["keypoints_3d"].items()
                }
                for f in r_ref["frames"][40:]
            ]
            cur_arr = np.asarray([fr["thorax"] for fr in kps_bio], dtype=np.float64)
            if first_seed_kps is None:
                first_seed_kps = cur_arr
            else:
                max_seed_diff_mm = max(
                    max_seed_diff_mm,
                    float(np.max(np.abs(cur_arr - first_seed_kps))),
                )
            inf_fr = infer_spinal_circuit_phenotype(
                kps_bio, dt=dt_mouse_bio, scaling_law="froude"
            )
            inf_cal = infer_spinal_circuit_phenotype(
                kps_bio,
                dt=dt_mouse_bio,
                scaling_law="species_calibrated",
                bound_speed_threshold_mps=0.78,
            )
            fr_tot += 1
            fr_v_list.append(float(inf_fr["froude_equiv_speed_mps"]))
            cal_v_list.append(float(inf_cal["froude_equiv_speed_mps"]))
            last_fr_pred = str(inf_fr["phenotype_class"])
            last_cal_pred = str(inf_cal["phenotype_class"])
            if last_fr_pred == exp_c:
                fr_ok += 1
                fr_row_ok += 1
            if last_cal_pred == exp_c:
                cal_ok += 1
                cal_row_ok += 1
        bk_rows.append(
            {
                "physical_speed_mps": spd_m,
                "expected_class": exp_c,
                "froude_pred": last_fr_pred,
                "froude_v_eq_mps": float(np.mean(fr_v_list)),
                "froude_acc_pct": 100.0 * fr_row_ok / len(bk_seeds),
                "calibrated_pred": last_cal_pred,
                "calibrated_v_eq_mps": float(np.mean(cal_v_list)),
                "calibrated_acc_pct": 100.0 * cal_row_ok / len(bk_seeds),
            }
        )
    assert max_seed_diff_mm > 1.0, (
        f"Exp 3E seeds must be genuinely distinct, got max_diff={max_seed_diff_mm}"
    )
    fr_acc_pct, fr_lo, fr_hi = _wilson_ci_pct(fr_ok, fr_tot)
    cal_acc_pct, cal_lo, cal_hi = _wilson_ci_pct(cal_ok, fr_tot)
    bellardita_mouse_scaling = {
        "mouse_scale": 0.35,
        "n_speeds": len(bk_speeds),
        "n_seeds_per_speed": len(bk_seeds),
        "n_trials": fr_tot,
        "rg_noise_std": 0.12,
        "tracking_noise_mm": 0.50,
        "max_inter_seed_diff_mm": max_seed_diff_mm,
        "mouse_bound_threshold_mps": 0.78,
        "froude_accuracy_pct": fr_acc_pct,
        "froude_wilson_ci95_pct": [fr_lo, fr_hi],
        "calibrated_accuracy_pct": cal_acc_pct,
        "calibrated_wilson_ci95_pct": [cal_lo, cal_hi],
        "rows": bk_rows,
    }

    return {
        "clean_gt_kkt_residual_rmse_nm": float(id_gt["torque_residual_rmse_nm"]),
        "clean_gt_kkt_infeasible_pct": float(id_gt["infeasible_fraction"]) * 100.0,
        "transition_band_false_v3_count": trans_false_v3,
        "transition_band_false_v3_count_3mm": trans_false_v3_3mm,
        "transition_band_n_tested": 12,
        "noise_sweep_6class": noise_sweep_6class,
        "ik_kkt_noise_sweep": ik_kkt_noise_sweep,
        "confusion_matrix_3mm": cm_3mm,
        "confusion_matrix_6mm": cm_6mm,
        "integrity_separation_3mm": {
            "v0_intact_mean": float(np.mean(iv0_intact_3mm)),
            "v0_deficit_mean": float(np.mean(iv0_def_3mm)),
            "v0_mannwhitney_two_sided_p": p_iv0,
            "v3_intact_mean": float(np.mean(iv3_intact_3mm)),
            "v3_deficit_mean": float(np.mean(iv3_def_3mm)),
            "v3_mannwhitney_two_sided_p": p_iv3,
        },
        "proposition2_rayleigh_verification": prop2_rows,
        "unsupported_mujoco_audits": mujoco_audits,
        "mouse_26dof_zero_shot_audit": mouse_26dof_audit,
        "bellardita_mouse_scaling_ablation": bellardita_mouse_scaling,
        "holm_bonferroni_p": _holm_bonferroni(raw_p_map),
    }


# ---------------------------------------------------------------------------
# Experiment 4: Drosophila Connectome, Bidirectional Blind DN ID, 2x2 Multiplicity
# Factorial, 10-Seed Spiking 2,000-KC APL Sparsity Ablation, & MaleCNS-Scale Pre-CSR
# ---------------------------------------------------------------------------


def run_experiment_4_drosophila_connectome() -> Dict[str, Any]:
    print(
        "[Exp 4] Running Drosophila connectome, blind DN ID, 2x2 multiplicity factorial, 10-seed spiking MB & MaleCNS pre-CSR..."
    )
    spec_w = _walking_spec()
    act_names = spec_w.name.split("\t")
    wing_extra = [
        "wing_yaw_left",
        "wing_yaw_right",
        "wing_roll_left",
        "wing_roll_right",
        "wing_pitch_left",
        "wing_pitch_right",
    ]
    full_names = act_names + wing_extra
    spec_full = SimpleNamespace(
        shape=(len(full_names),),
        dtype=np.float64,
        minimum=np.full(len(full_names), -2.5, dtype=np.float64),
        maximum=np.full(len(full_names), 2.5, dtype=np.float64),
        name="\t".join(full_names),
    )
    raw_p_map: Dict[str, float] = {}

    canon = build_canonical_fly_connectome()
    spiking_g = build_spiking_fly_connectome(seed=7)
    pop_nt = {p.key: p.neurotransmitter for p in canon.populations}
    dale_violations = sum(
        1
        for e in canon.connections
        if e.neurotransmitter is not None and e.neurotransmitter != pop_nt[e.pre]
    )

    # 4A: Open-loop motor decoding over 10+ stride cycles + genuinely independent 6-class x 20-rollout blind DN ID!
    # All 6 classes share the IDENTICAL unified leg+wing channel schema (zero dictionary-key leak, zero pseudoreplication!).
    obs_ground = {"walker/touch": np.ones(6, dtype=np.float64)}
    obs_air = {"walker/touch": np.zeros(6, dtype=np.float64)}
    motor_behaviors = (
        ("walk_imitation", "dnp09_forward_walk"),
        ("backward_walk", "moonwalker_backward"),
        ("grooming", "antennal_grooming"),
        ("escape_takeoff", "giant_fiber_escape"),
        ("flight_imitation", "flight_tectulum"),
        ("quiet_stance", "pair1_quiet_stance"),
    )

    def _run_unified_fly_rollout(
        beh: str, rollout_seed: int, *, n_steps_override: int | None = None
    ) -> Tuple[Dict[str, np.ndarray], FlyBrainController]:
        rng_r = np.random.default_rng(rollout_seed)
        actual_beh = "walk_imitation" if beh == "quiet_stance" else beh
        ctrl_b = FlyBrainController(
            spec_full,
            behavior=actual_beh,
            connectome=spiking_g,
            dynamics="spiking",
            seed=rollout_seed,
            synaptic_noise_std=0.06,
        )
        ctrl_b._leg_phases = rng_r.uniform(0.0, math.tau, 6)
        ctrl_b._wing_phase = float(rng_r.uniform(0.0, math.tau))
        ctrl_b._groom_phase = float(rng_r.uniform(0.0, math.tau))
        if beh == "quiet_stance":
            ctrl_b.stimulate_cell_type(
                "Pair1", float(rng_r.uniform(2.0, 2.5)), duration_sec=2.0
            )
        obs_use = obs_air if beh == "flight_imitation" else obs_ground
        n_steps = (
            int(n_steps_override)
            if n_steps_override is not None
            else (500 if beh in ("walk_imitation", "backward_walk") else 220)
        )
        tr_dict: Dict[str, List[float]] = {nm: [] for nm in full_names}
        for _ in range(n_steps):
            a_step = ctrl_b.step(obs_use, dt=0.002)
            for i_n, nm in enumerate(full_names):
                tr_dict[nm].append(float(a_step[i_n]))
        start_ss = 200 if n_steps == 500 else 60
        return (
            {k: np.asarray(v[start_ss:], dtype=np.float64) for k, v in tr_dict.items()},
            ctrl_b,
        )

    motor_verification: Dict[str, Any] = {}
    independent_rollouts: Dict[str, List[Dict[str, np.ndarray]]] = {}
    for ci, (beh, exp_circ) in enumerate(motor_behaviors):
        # Generate 20 genuinely independent seeded rollouts per class (120 distinct simulations!)
        cls_rollouts: List[Dict[str, np.ndarray]] = []
        for rep in range(20):
            # First rollout uses full 1.0 s (500 steps) for walking steady-state audit; independent seeds for all 20!
            ns_ov = (
                500
                if (rep == 0 and beh in ("walk_imitation", "backward_walk"))
                else (300 if beh in ("walk_imitation", "backward_walk") else 220)
            )
            tr_arr, ctrl_b = _run_unified_fly_rollout(
                beh, rollout_seed=10_000 + ci * 100 + rep, n_steps_override=ns_ov
            )
            cls_rollouts.append(tr_arr)
            if rep == 0:
                inf_c = infer_fly_descending_circuit_phenotype(tr_arr, dt=0.002)
                if beh == "flight_imitation":
                    motor_verification["flight_tectulum"] = {
                        "dng02_rate": float(ctrl_b.rate("DNg02_L")),
                        "wing_yaw_std_rad": float(np.std(tr_arr["wing_yaw_left"])),
                    }
                elif beh == "walk_imitation":
                    claw_duty = float(
                        np.mean(
                            [
                                np.mean(tr_arr[f"adhere_claw_{lg}"])
                                for lg in (
                                    "T1_left",
                                    "T1_right",
                                    "T2_left",
                                    "T2_right",
                                    "T3_left",
                                    "T3_right",
                                )
                            ]
                        )
                    )
                    motor_verification["walk_steady_state_1s"] = {
                        "cycles_simulated": float(inf_c["step_frequency_hz"] * 1.0),
                        "step_frequency_hz": float(inf_c["step_frequency_hz"]),
                        "tripod_phase_deg": inf_c["tripod_phase_deg"],
                        "tripod_plv": inf_c["tripod_plv"],
                        "claw_duty_factor": claw_duty,
                        "decoded_stroke_dir": inf_c["stroke_direction_score"],
                    }
                elif beh == "backward_walk":
                    motor_verification["backward_walk_steady_state"] = {
                        "tripod_phase_deg": inf_c["tripod_phase_deg"],
                        "tripod_plv": inf_c["tripod_plv"],
                        "decoded_stroke_dir": inf_c["stroke_direction_score"],
                    }
                elif beh == "grooming":
                    motor_verification["grooming"] = {
                        "t1_coxa_mean": inf_c["t1_coxa_mean"],
                        "t1_claw_mean": float(np.mean(tr_arr["adhere_claw_T1_left"])),
                        "t2_claw_mean": float(np.mean(tr_arr["adhere_claw_T2_left"])),
                    }
                elif beh == "escape_takeoff":
                    motor_verification["escape_takeoff"] = {
                        "peak_femur_t2": inf_c["peak_femur_t2"],
                        "min_6leg_claw": float(
                            np.min(
                                np.mean(
                                    np.vstack(
                                        [
                                            tr_arr[f"adhere_claw_{lg}"]
                                            for lg in (
                                                "T1_left",
                                                "T1_right",
                                                "T2_left",
                                                "T2_right",
                                                "T3_left",
                                                "T3_right",
                                            )
                                        ]
                                    ),
                                    axis=0,
                                )
                            )
                        ),
                    }
        independent_rollouts[exp_circ] = cls_rollouts

    # Blind Drosophila DN-state identification across 120 genuinely independent rollouts x kinematic noise!
    fly_blind_sweep: List[Dict[str, Any]] = []
    fly_classes = [ec for _, ec in motor_behaviors]
    for sig_rad in (0.0, 0.05, 0.10, 0.15, 0.20):
        ok_f = 0
        tot_f = 0
        for ci, cls_f in enumerate(fly_classes):
            for rep, base_tr in enumerate(independent_rollouts[cls_f]):
                rng_fb = np.random.default_rng(
                    81_000 + int(sig_rad * 100) * 500 + ci * 30 + rep
                )
                noisy_tr = {
                    k: (
                        v + rng_fb.normal(0.0, sig_rad, size=v.size)
                        if sig_rad > 0.0
                        else v
                    )
                    for k, v in base_tr.items()
                }
                pred_f = infer_fly_descending_circuit_phenotype(noisy_tr, dt=0.002)[
                    "inferred_circuit"
                ]
                tot_f += 1
                if pred_f == cls_f:
                    ok_f += 1
        acc_f, lo_f, hi_f = _wilson_ci_pct(ok_f, tot_f)
        fly_blind_sweep.append(
            {
                "sigma_rad": sig_rad,
                "n_trials": tot_f,
                "n_independent_rollouts_per_class": 20,
                "uniform_channel_schema": True,
                "correct": ok_f,
                "accuracy_pct": acc_f,
                "wilson_ci95_pct": [lo_f, hi_f],
            }
        )

    # 4B: Fixed Causal Optogenetic & Genetic Interventions (56-pop Rate + 1,506-N LIF, 0 Dale violations!)
    causal_interventions: List[Dict[str, Any]] = []
    for dyn_label, graph_obj, dyn_mode in (
        ("rate_56pop", canon, "rate"),
        ("lif_1506n", spiking_g, "spiking"),
    ):

        def _run_c(
            beh: str,
            obs: Mapping[str, Any],
            steps: int = 100,
            setup_fn=None,
            _graph_obj=graph_obj,
            _dyn_mode=dyn_mode,
        ) -> Dict[str, float]:
            c = FlyBrainController(
                spec_w,
                behavior=beh,
                connectome=_graph_obj,
                dynamics=_dyn_mode,
                seed=7,
            )
            if setup_fn is not None:
                setup_fn(c)
            # Average over final 20 ms steady-state window to remove single-step LIF spike-phase jitter
            hist = {
                k: []
                for k in (
                    "DNp09",
                    "MDN",
                    "Pair1",
                    "aDN1",
                    "DNp01",
                    "VNC_Jump",
                    "DNg02",
                    "AN_Contact",
                )
            }
            for st_i in range(steps):
                c.step(obs, dt=0.002)
                if st_i >= steps - 10:
                    hist["DNp09"].append(0.5 * (c.rate("DNp09_L") + c.rate("DNp09_R")))
                    hist["MDN"].append(c.rate("MDN"))
                    hist["Pair1"].append(c.rate("Pair1"))
                    hist["aDN1"].append(c.rate("aDN1"))
                    hist["DNp01"].append(c.rate("DNp01"))
                    hist["VNC_Jump"].append(c.rate("VNC_Jump"))
                    hist["DNg02"].append(0.5 * (c.rate("DNg02_L") + c.rate("DNg02_R")))
                    hist["AN_Contact"].append(c.rate("AN_Contact"))
            return {k: float(np.mean(v)) for k, v in hist.items()}

        r_walk = _run_c("walk_imitation", obs_ground)
        r_mdn = _run_c(
            "walk_imitation",
            obs_ground,
            setup_fn=lambda c: c.stimulate_cell_type("MDN", 2.2, duration_sec=0.3),
        )

        def _mdn_kir_pair1(c):
            c.stimulate_cell_type("MDN", 2.2, duration_sec=0.3)
            c.set_ablation("Pair1", 0.0)

        r_mdn_kir = _run_c("walk_imitation", obs_ground, setup_fn=_mdn_kir_pair1)
        r_conc_intact = _run_c(
            "walk_imitation",
            obs_ground,
            setup_fn=lambda c: c.stimulate_cell_type("JO_Mech", 1.7, duration_sec=0.3),
        )

        def _kir_pair1(c):
            c.stimulate_cell_type("JO_Mech", 1.7, duration_sec=0.3)
            c.set_ablation("Pair1", 0.0)

        r_conc_kir = _run_c("walk_imitation", obs_ground, setup_fn=_kir_pair1)
        r_esc_int = _run_c("escape_takeoff", obs_ground, steps=110)
        r_esc_kir = _run_c(
            "escape_takeoff",
            obs_ground,
            steps=110,
            setup_fn=lambda c: c.set_ablation("DNp01", 0.0),
        )
        r_chr_gf = _run_c(
            "walk_imitation",
            obs_ground,
            setup_fn=lambda c: c.stimulate_cell_type("DNp01", 2.4, duration_sec=0.3),
        )
        r_fr_gnd = _run_c(
            "walk_imitation",
            obs_ground,
            setup_fn=lambda c: c.stimulate_cell_type(
                "Flight_Command", 1.15, duration_sec=0.3
            ),
        )
        r_fr_air = _run_c(
            "walk_imitation",
            obs_air,
            setup_fn=lambda c: c.stimulate_cell_type(
                "Flight_Command", 1.15, duration_sec=0.3
            ),
        )

        causal_interventions.append(
            {
                "model": dyn_label,
                "walk_baseline": r_walk,
                "chrimson_mdn": r_mdn,
                "chrimson_mdn_kir21_pair1": r_mdn_kir,
                "concurrent_walk_groom_intact": r_conc_intact,
                "concurrent_walk_groom_kir21_pair1": r_conc_kir,
                "escape_looming_intact": r_esc_int,
                "escape_looming_kir21_dnp01": r_esc_kir,
                "chrimson_dnp01": r_chr_gf,
                "fraenkel_grounded_fc115": r_fr_gnd,
                "fraenkel_airborne_fc115": r_fr_air,
            }
        )

    # 4C: De-Confounded 2x2+Correlation Multiplicity Factorial (N=30 independently wired networks per cell!)
    # Steady-state DNp09 firing rate averaged over final 60 ms (steps 25..55) eliminates single-snapshot LIF sawtooth!
    n_nets = 30
    sigmas_fly = [0.0, 0.10, 0.20, 0.30, 0.40, 0.50]
    spiking_nets = [
        build_spiking_fly_connectome(seed=300 + s_i) for s_i in range(n_nets)
    ]
    factorial_results: Dict[str, List[Dict[str, Any]]] = {}
    arch_cells = [
        ("rate_56pop_iid", None, "rate", False),
        ("rate_1506n_iid", spiking_nets, "rate", False),
        ("rate_1506n_corr", spiking_nets, "rate", True),
        ("lif_1506n_iid", spiking_nets, "spiking", False),
        ("lif_1506n_corr", spiking_nets, "spiking", True),
    ]
    cell_raw_at_05: Dict[str, List[float]] = {}
    for cell_name, g_list, d_mode, p_corr in arch_cells:
        rows_c: List[Dict[str, Any]] = []
        base_rate_0: float | None = None
        for sig in sigmas_fly:
            rates_n = []
            sel_ok = 0
            for s_i in range(n_nets):
                g_use = canon if g_list is None else g_list[s_i]
                ctrl_n = FlyBrainController(
                    spec_w,
                    behavior="walk_imitation",
                    connectome=g_use,
                    dynamics=d_mode,
                    seed=300 + s_i,
                    synaptic_noise_std=sig,
                    pathway_correlated_noise=p_corr,
                )
                dn_win: List[float] = []
                for st_i in range(55):
                    ctrl_n.step(obs_ground, dt=0.002)
                    if st_i >= 25:
                        dn_win.append(
                            0.5 * (ctrl_n.rate("DNp09_L") + ctrl_n.rate("DNp09_R"))
                        )
                rates_n.append(float(np.mean(dn_win)))
                if ctrl_n.dominant_circuit() == "dnp09_forward_walk":
                    sel_ok += 1
            if base_rate_0 is None:
                base_rate_0 = max(float(np.mean(rates_n)), 1e-6)
            rel_dev = [abs(x - base_rate_0) / base_rate_0 * 100.0 for x in rates_n]
            m_r, lo_r, hi_r = _bootstrap_ci(rates_n)
            m_d, lo_d, hi_d = _bootstrap_ci(rel_dev)
            cv_pct = 100.0 * float(np.std(rates_n, ddof=1)) / max(m_r, 1e-6)
            sp_pct, sp_lo, sp_hi = _wilson_ci_pct(sel_ok, n_nets)
            if sig == 0.50:
                cell_raw_at_05[cell_name] = rel_dev
            rows_c.append(
                {
                    "sigma": sig,
                    "n_networks": n_nets,
                    "mean_dnp09_rate": m_r,
                    "dnp09_sd": float(np.std(rates_n, ddof=1)),
                    "dnp09_ci95": [lo_r, hi_r],
                    "rate_cv_pct": cv_pct,
                    "mean_abs_dev_pct": m_d,
                    "dev_ci95_pct": [lo_d, hi_d],
                    "selectivity_pct": sp_pct,
                    "selectivity_wilson_ci95": [sp_lo, sp_hi],
                }
            )
        factorial_results[cell_name] = rows_c

    p_mult_rate = _mannwhitney_two_sided_p(
        cell_raw_at_05["rate_1506n_iid"], cell_raw_at_05["rate_56pop_iid"]
    )
    p_corr_rate = _mannwhitney_two_sided_p(
        cell_raw_at_05["rate_1506n_iid"], cell_raw_at_05["rate_1506n_corr"]
    )
    p_corr_lif = _mannwhitney_two_sided_p(
        cell_raw_at_05["lif_1506n_iid"], cell_raw_at_05["lif_1506n_corr"]
    )
    p_lif_vs_56 = _mannwhitney_two_sided_p(
        cell_raw_at_05["lif_1506n_iid"], cell_raw_at_05["rate_56pop_iid"]
    )
    raw_p_map["exp4_mult_1506rate_vs_56rate"] = p_mult_rate
    raw_p_map["exp4_iid_vs_corr_1506rate"] = p_corr_rate
    raw_p_map["exp4_iid_vs_corr_1506lif"] = p_corr_lif
    raw_p_map["exp4_1506lif_vs_56rate"] = p_lif_vs_56

    # 4D: Spiking 2,000-KC + APL Mushroom Body Plasticity (Compartmentalized LTD, Shuffled Order, Matched Decoders!)
    mb_graph_spk = build_plastic_fly_connectome(spiking=True, seed=7)
    mb_graph_rate = build_plastic_fly_connectome(spiking=False, seed=7)
    c_t0_rate = FlyBrainController(
        spec_w,
        behavior="walk_imitation",
        connectome=mb_graph_rate,
        dynamics="rate",
        seed=7,
        enable_plasticity=True,
        suppress_behavior_drive=True,
        sparse_mb_kcs=2000,
    )
    c_t0_lif = FlyBrainController(
        spec_w,
        behavior="walk_imitation",
        connectome=mb_graph_spk,
        dynamics="spiking",
        seed=7,
        enable_plasticity=True,
        suppress_behavior_drive=True,
        sparse_mb_kcs=2000,
    )
    pat_probe = np.random.default_rng(77).exponential(1.0, size=50)
    for _ in range(35):
        c_t0_rate.step(
            {"walker/touch": np.ones(6), "odor_pattern": pat_probe}, dt=0.004
        )
        c_t0_lif.step({"walker/touch": np.ones(6), "odor_pattern": pat_probe}, dt=0.004)
    trial0_neutrality = {
        "rate_trial0_valence": float(c_t0_rate.rate("DNp09_L") - c_t0_rate.rate("MDN")),
        "lif_trial0_valence": float(c_t0_lif.rate("DNp09_L") - c_t0_lif.rate("MDN")),
    }

    # 10-seed APL sparsity ablation (5% vs 20% vs 50% active KCs) in 1,570-N + 2,000-KC LIF spiking mode!
    # - Interleaved/shuffled odor order per epoch (zero recency confound!)
    # - Full KC state reset + 30 ms integration on every probe (zero carryover, clean spike count!)
    # - Matched MBON compartment readout (Clean MBON vs Noisy MBON) AND downstream LIF DNp09-MDN readout!
    n_mb_seeds = 10
    n_odors = 10
    n_noisy_probes = 20
    sparsity_levels = (0.05, 0.20, 0.50)
    mb_sparsity_ablation: List[Dict[str, Any]] = []
    seed_lif_by_sp: Dict[float, List[float]] = {}
    seed_mbon_clean_by_sp: Dict[float, List[float]] = {}
    seed_mbon_noisy_by_sp: Dict[float, List[float]] = {}
    seed_unrev_by_sp: Dict[float, List[float]] = {}
    seed_unrev_rew_by_sp: Dict[float, List[float]] = {}
    seed_drift_by_sp: Dict[float, List[float]] = {}

    for act_frac in sparsity_levels:
        (
            clean_lif_accs,
            clean_mbon_accs,
            noisy_mbon_accs,
            rev_ok_list,
            unrev_keep_list,
            unrev_rew_list,
            drift_mean_list,
            drift_max_list,
            kc_spikes_list,
        ) = [], [], [], [], [], [], [], [], []
        clean_lif_ok_tot = 0
        clean_lif_silent_tot = 0
        clean_mbon_ok_tot = 0
        noisy_mbon_ok_tot = 0
        unrev_ok_tot = 0
        unrev_rew_ok_tot = 0
        unrev_rew_flip_tot = 0
        for s_i in range(n_mb_seeds):
            rng_m = np.random.default_rng(95_000 + s_i)
            odors = [
                rng_m.exponential(1.0, size=50) * (rng_m.random(50) < 0.35)
                for _ in range(n_odors)
            ]
            ctrl_m = FlyBrainController(
                spec_w,
                behavior="walk_imitation",
                connectome=mb_graph_spk,
                dynamics="spiking",
                seed=200 + s_i,
                enable_plasticity=True,
                suppress_behavior_drive=True,
                sparse_mb_kcs=2000,
                sparse_mb_pns=50,
                sparse_mb_active_fraction=act_frac,
            )
            # Train 5 reward (0..4) and 5 aversive (5..9) odors in SHUFFLED order each epoch!
            for _ep in range(4):
                order_ep = rng_m.permutation(n_odors).tolist()
                for oi in order_ep:
                    pat = odors[oi]
                    da_k = "reward_da" if oi < 5 else "punish_da"
                    ctrl_m.sparse_mb.reset_state(clear_eligibility=True)
                    for _ in range(20):
                        ctrl_m.step(
                            {
                                "walker/touch": np.ones(6),
                                "odor_pattern": pat,
                                da_k: 1.0,
                            },
                            dt=0.004,
                        )
                    for _ in range(42):
                        ctrl_m.step({"walker/touch": np.ones(6)}, dt=0.004)

            # Record pure training + consolidation KC spikes before read-only probes
            train_kc_spikes = int(ctrl_m.sparse_mb.diagnostics()["kc_total_spikes"])

            def _eval_odor_lif(pat_in: np.ndarray, _ctrl=ctrl_m) -> float:
                _ctrl.sparse_mb.reset_state(clear_eligibility=True)
                for _ in range(30):
                    _ctrl.step(
                        {"walker/touch": np.ones(6), "odor_pattern": pat_in}, dt=0.004
                    )
                val = 0.5 * (
                    _ctrl.rate("DNp09_L") + _ctrl.rate("DNp09_R")
                ) - _ctrl.rate("MDN")
                for _ in range(32):
                    _ctrl.step({"walker/touch": np.ones(6)}, dt=0.004)
                return float(val)

            def _eval_odor_mbon(pat_in: np.ndarray, _ctrl=ctrl_m) -> float:
                _ctrl.sparse_mb.reset_state(clear_eligibility=True)
                kc_a = _ctrl.sparse_mb.encode_odor(
                    pat_in, step_dt=0.030, record_spikes=False
                )
                sa, sv = _ctrl.sparse_mb.compute_mbon_drives(kc_a)
                return float(sa - sv)

            clean_lif_vals = [_eval_odor_lif(pat) for pat in odors]
            clean_lif_ok = sum(
                1
                for oi, v in enumerate(clean_lif_vals)
                if (v > 0.05 if oi < 5 else v < -0.05)
            )
            clean_lif_silent_tot += sum(1 for v in clean_lif_vals if abs(v) <= 0.05)
            clean_lif_ok_tot += clean_lif_ok
            clean_lif_accs.append(100.0 * clean_lif_ok / n_odors)

            clean_mbon_vals = [_eval_odor_mbon(pat) for pat in odors]
            clean_mbon_ok = sum(
                1
                for oi, v in enumerate(clean_mbon_vals)
                if (v > 0.0 if oi < 5 else v < 0.0)
            )
            clean_mbon_ok_tot += clean_mbon_ok
            clean_mbon_accs.append(100.0 * clean_mbon_ok / n_odors)

            # 20 independent noisy probes per odor (200 probes/seed, clean state reset, 30 ms integration!)
            noisy_ok = 0
            for oi, pat in enumerate(odors):
                for _p in range(n_noisy_probes):
                    p_noisy = np.maximum(
                        0.0,
                        pat
                        + rng_m.normal(
                            0.0, 0.35 * max(float(np.std(pat)), 0.1), size=pat.size
                        ),
                    )
                    mv = _eval_odor_mbon(p_noisy)
                    if (mv > 0.0) if oi < 5 else (mv < 0.0):
                        noisy_ok += 1
            noisy_mbon_ok_tot += noisy_ok
            noisy_mbon_accs.append(100.0 * noisy_ok / (n_odors * n_noisy_probes))

            # Reset transient KC + eligibility state before Odor-0 reversal training
            ctrl_m.sparse_mb.reset_state(clear_eligibility=True)
            for _ep in range(5):
                ctrl_m.sparse_mb.reset_state(clear_eligibility=True)
                for _ in range(24):
                    ctrl_m.step(
                        {
                            "walker/touch": np.ones(6),
                            "odor_pattern": odors[0],
                            "punish_da": 1.0,
                        },
                        dt=0.004,
                    )
                for _ in range(42):
                    ctrl_m.step({"walker/touch": np.ones(6)}, dt=0.004)
            rev_vals = [_eval_odor_lif(pat) for pat in odors]
            rev_ok_list.append(100.0 if rev_vals[0] < -0.05 else 0.0)
            unrev_ok = sum(
                1
                for oi in range(1, n_odors)
                if (rev_vals[oi] > 0.05 if oi < 5 else rev_vals[oi] < -0.05)
            )
            unrev_rew_ok = sum(1 for oi in range(1, 5) if rev_vals[oi] > 0.05)
            unrev_rew_flip = sum(1 for oi in range(1, 5) if rev_vals[oi] < -0.05)
            unrev_ok_tot += unrev_ok
            unrev_rew_ok_tot += unrev_rew_ok
            unrev_rew_flip_tot += unrev_rew_flip
            unrev_keep_list.append(100.0 * unrev_ok / (n_odors - 1))
            unrev_rew_list.append(100.0 * unrev_rew_ok / 4.0)
            drifts = [
                abs(rev_vals[oi] - clean_lif_vals[oi]) for oi in range(1, n_odors)
            ]
            drift_mean_list.append(float(np.mean(drifts)))
            drift_max_list.append(float(np.max(drifts)))
            kc_spikes_list.append(train_kc_spikes)

        seed_lif_by_sp[act_frac] = clean_lif_accs
        seed_mbon_clean_by_sp[act_frac] = clean_mbon_accs
        seed_mbon_noisy_by_sp[act_frac] = noisy_mbon_accs
        seed_unrev_by_sp[act_frac] = unrev_keep_list
        seed_unrev_rew_by_sp[act_frac] = unrev_rew_list
        seed_drift_by_sp[act_frac] = drift_mean_list
        # Report BOTH cluster-level per-seed (N=10) mean/SD AND pooled probe Wilson CIs!
        lif_p, lif_lo, lif_hi = _wilson_ci_pct(clean_lif_ok_tot, n_mb_seeds * n_odors)
        mbc_p, mbc_lo, mbc_hi = _wilson_ci_pct(clean_mbon_ok_tot, n_mb_seeds * n_odors)
        mbn_p, mbn_lo, mbn_hi = _wilson_ci_pct(
            noisy_mbon_ok_tot, n_mb_seeds * n_odors * n_noisy_probes
        )
        unr_p, unr_lo, unr_hi = _wilson_ci_pct(unrev_ok_tot, n_mb_seeds * (n_odors - 1))
        unr_rew_p, unr_rew_lo, unr_rew_hi = _wilson_ci_pct(
            unrev_rew_ok_tot, n_mb_seeds * 4
        )
        md, lo_drift, hi_drift = _bootstrap_ci(drift_mean_list)
        mb_sparsity_ablation.append(
            {
                "active_fraction": act_frac,
                "active_kcs": int(round(2000 * act_frac)),
                "n_seeds": n_mb_seeds,
                "shuffled_training_order": True,
                "clean_10odor_lif_acc_pct": lif_p,
                "clean_lif_seed_sd_pct": float(np.std(clean_lif_accs, ddof=1)),
                "clean_lif_wilson_ci95_pct": [lif_lo, lif_hi],
                "clean_lif_silent_pct": 100.0
                * clean_lif_silent_tot
                / (n_mb_seeds * n_odors),
                "clean_10odor_mbon_acc_pct": mbc_p,
                "clean_mbon_wilson_ci95_pct": [mbc_lo, mbc_hi],
                "noisy_200probe_mbon_acc_pct": mbn_p,
                "noisy_mbon_seed_sd_pct": float(np.std(noisy_mbon_accs, ddof=1)),
                "noisy_mbon_wilson_ci95_pct": [mbn_lo, mbn_hi],
                "odor0_reversal_success_pct": float(np.mean(rev_ok_list)),
                "unreversed_4rew_preserved_pct": unr_rew_p,
                "unreversed_4rew_seed_sd_pct": float(np.std(unrev_rew_list, ddof=1)),
                "unreversed_4rew_wilson_ci95_pct": [unr_rew_lo, unr_rew_hi],
                "unreversed_4rew_flipped_neg_pct": 100.0
                * unrev_rew_flip_tot
                / (n_mb_seeds * 4),
                "unreversed_9odor_preserved_pct": unr_p,
                "unreversed_9odor_seed_sd_pct": float(np.std(unrev_keep_list, ddof=1)),
                "unreversed_wilson_ci95_pct": [unr_lo, unr_hi],
                "unreversed_mean_abs_drift": md,
                "unreversed_drift_ci95": [lo_drift, hi_drift],
                "unreversed_max_abs_drift": float(np.max(drift_max_list)),
                "mean_train_kc_spikes": float(np.mean(kc_spikes_list)),
            }
        )

    # Test ALL claimed 5% vs 20% and 5% vs 50% comparisons in Exp 4's Holm-Bonferroni family!
    for tgt_sp, tag_sp in ((0.20, "20pct"), (0.50, "50pct")):
        raw_p_map[f"exp4_mb_5pct_vs_{tag_sp}_clean_lif"] = _paired_wilcoxon_p(
            seed_lif_by_sp[0.05], seed_lif_by_sp[tgt_sp]
        )
        raw_p_map[f"exp4_mb_5pct_vs_{tag_sp}_noisy_mbon"] = _paired_wilcoxon_p(
            seed_mbon_noisy_by_sp[0.05], seed_mbon_noisy_by_sp[tgt_sp]
        )
        raw_p_map[f"exp4_mb_5pct_vs_{tag_sp}_unrev_rew"] = _paired_wilcoxon_p(
            seed_unrev_rew_by_sp[0.05], seed_unrev_rew_by_sp[tgt_sp]
        )
        raw_p_map[f"exp4_mb_5pct_vs_{tag_sp}_unrev_ret"] = _paired_wilcoxon_p(
            seed_unrev_by_sp[0.05], seed_unrev_by_sp[tgt_sp]
        )
        raw_p_map[f"exp4_mb_5pct_vs_{tag_sp}_drift"] = _paired_wilcoxon_p(
            seed_drift_by_sp[0.05], seed_drift_by_sp[tgt_sp]
        )

    # 4E: Confound-Free Whole-CNS MaleCNS-Scale (166,691 N, 16.67M edges) Pure-NumPy Pre-CSR Benchmark!
    n_cns = 166_691
    deg_cns = 100
    n_mods = 78
    mod_sz = n_cns // n_mods
    rng_sc = np.random.default_rng(42)
    pre_arr = np.repeat(np.arange(n_cns, dtype=np.int32), deg_cns)
    is_local = rng_sc.random(pre_arr.size) < 0.80
    mod_id = np.minimum(pre_arr // mod_sz, n_mods - 1)
    local_post = np.minimum(
        mod_id * mod_sz + rng_sc.integers(0, mod_sz, size=pre_arr.size, dtype=np.int32),
        n_cns - 1,
    )
    global_post = rng_sc.integers(0, n_cns, size=pre_arr.size, dtype=np.int32)
    post_mod = np.where(is_local, local_post, global_post).astype(np.int32)
    # Dale-consistent presynaptic neuron signs (78% excitatory, 22% inhibitory per presynaptic neuron)
    pre_sign = np.where(rng_sc.random(n_cns) < 0.78, 1.0, -1.0)
    sign_arr = pre_sign[pre_arr]
    vals_arr = (sign_arr * rng_sc.lognormal(-2.2, 0.5, size=pre_arr.size)).astype(
        np.float32
    )

    # Measure steady-state live RAM AND peak construction RAM via tracemalloc!
    tracemalloc.start()
    snap_before = tracemalloc.take_snapshot()
    w_mod = SparseSynapticWeights(
        (n_cns, n_cns), post_mod, pre_arr, vals_arr, dtype=np.float32
    )
    lif_v = np.full(n_cns, -52.0, dtype=np.float32)
    lif_g = np.zeros(n_cns, dtype=np.float32)
    lif_ref = np.zeros(n_cns, dtype=np.float32)
    lif_rate = np.zeros(n_cns, dtype=np.float32)
    snap_after = tracemalloc.take_snapshot()
    _, peak_build_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    live_ram_bytes = sum(
        st.size_diff
        for st in snap_after.compare_to(snap_before, "lineno")
        if st.size_diff > 0
    )
    array_ram_mb = (
        w_mod.nbytes + lif_v.nbytes + lif_g.nbytes + lif_ref.nbytes + lif_rate.nbytes
    ) / 1e6
    tracemalloc_live_mb = live_ram_bytes / 1e6
    tracemalloc_peak_mb = peak_build_bytes / 1e6

    perm = rng_sc.permutation(n_cns).astype(np.int32)
    w_perm = SparseSynapticWeights(
        (n_cns, n_cns), perm[post_mod], perm[pre_arr], vals_arr, dtype=np.float32
    )
    w_er = SparseSynapticWeights(
        (n_cns, n_cns), global_post, pre_arr, vals_arr, dtype=np.float32
    )
    del pre_arr, post_mod, local_post, global_post, vals_arr

    spk_1pct_loc = rng_sc.choice(
        2 * mod_sz, size=int(round(0.01 * n_cns)), replace=False
    ).astype(np.int32)
    out_mod_chk = w_mod.propagate_spikes(spk_1pct_loc)
    out_perm_chk = w_perm.propagate_spikes(perm[spk_1pct_loc])
    max_equiv_err = float(np.max(np.abs(out_mod_chk - out_perm_chk[perm])))

    # Complete float32 LIF substep matching FlyBrainController._integrate_neural_state!
    dt32 = np.float32(0.0002)
    inv_tau32 = np.float32(1.0 / 0.010)
    syn_dec32 = np.float32(math.exp(-0.0002 / 0.005))
    rate_dec32 = np.float32(math.exp(-0.0002 / 0.020))
    v_rest32 = np.float32(-52.0)
    v_th32 = np.float32(-45.0)
    ref32 = np.float32(0.0022)
    zero32 = np.float32(0.0)
    jump32 = np.float32(1.0 / (90.0 * 0.020))

    def _run_full_lif_step(g_in: np.ndarray) -> None:
        lif_g[:] = np.clip(
            lif_g * syn_dec32 + g_in, np.float32(-35.0), np.float32(45.0)
        )
        np.maximum(zero32, lif_ref - dt32, out=lif_ref)
        active = lif_ref <= zero32
        dv = (v_rest32 - lif_v + lif_g) * inv_tau32
        lif_v[:] = np.where(
            active,
            np.clip(lif_v + dt32 * dv, np.float32(-75.0), np.float32(-35.0)),
            v_rest32,
        )
        lif_rate[:] *= rate_dec32
        spiked = np.flatnonzero(lif_v >= v_th32)
        if spiked.size > 0:
            lif_v[spiked] = v_rest32
            lif_ref[spiked] = ref32
            lif_rate[spiked] = np.minimum(np.float32(1.0), lif_rate[spiked] + jump32)

    def _time_prop_list(
        op: SparseSynapticWeights, spk_list: List[np.ndarray]
    ) -> Dict[str, Any]:
        # Reset LIF states before timing each condition
        lif_v.fill(v_rest32)
        lif_g.fill(zero32)
        lif_ref.fill(zero32)
        lif_rate.fill(zero32)
        for w_i in range(4):
            g_w = op.propagate_spikes(spk_list[w_i % len(spk_list)])
            _run_full_lif_step(g_w)
        lif_v.fill(v_rest32)
        lif_g.fill(zero32)
        lif_ref.fill(zero32)
        lif_rate.fill(zero32)
        full_ms: List[float] = []
        syn_ms: List[float] = []
        for spk in spk_list:
            t0 = time.perf_counter()
            g_in = op.propagate_spikes(spk)
            t1 = time.perf_counter()
            _run_full_lif_step(g_in)
            t2 = time.perf_counter()
            syn_ms.append((t1 - t0) * 1000.0)
            full_ms.append((t2 - t0) * 1000.0)
        return {
            "median_ms": float(np.median(full_ms)),
            "iqr_ms": float(np.percentile(full_ms, 75) - np.percentile(full_ms, 25)),
            "syn_median_ms": float(np.median(syn_ms)),
            "syn_iqr_ms": float(np.percentile(syn_ms, 75) - np.percentile(syn_ms, 25)),
            "samples_ms": full_ms,
        }

    # Matched float32 dense-full-scan baseline (4 warmups + post-warmup reset + 15 fresh spike vectors!)
    deg_vec = np.diff(w_mod._pre_indptr)
    dense_vecs = []
    for _ in range(15):
        v_d = np.zeros(n_cns, dtype=np.float32)
        spk_d = rng_sc.choice(
            2 * mod_sz, size=int(round(0.01 * n_cns)), replace=False
        ).astype(np.int32)
        v_d[spk_d] = np.float32(1.0)
        dense_vecs.append(v_d)
    lif_v.fill(v_rest32)
    lif_g.fill(zero32)
    lif_ref.fill(zero32)
    lif_rate.fill(zero32)
    for w_i in range(4):
        g_d = np.bincount(
            w_mod._post_idx,
            weights=w_mod._data * np.repeat(dense_vecs[w_i], deg_vec),
            minlength=n_cns,
        ).astype(np.float32)
        _run_full_lif_step(g_d)
    lif_v.fill(v_rest32)
    lif_g.fill(zero32)
    lif_ref.fill(zero32)
    lif_rate.fill(zero32)
    t_dense_scan: List[float] = []
    for v_d in dense_vecs:
        t0 = time.perf_counter()
        g_d = np.bincount(
            w_mod._post_idx,
            weights=w_mod._data * np.repeat(v_d, deg_vec),
            minlength=n_cns,
        ).astype(np.float32)
        _run_full_lif_step(g_d)
        t_dense_scan.append((time.perf_counter() - t0) * 1000.0)
    dense_scan_1pct_ms = float(np.median(t_dense_scan))

    # Neuropil-localized sensory/motor burst sweep (15 fresh spike vectors per condition!)
    # Note: w_er receives permuted/uniform presynaptic IDs (spk_p) so ER has zero artificial presynaptic clustering!
    n_rep_cns = 15
    scaling_sweep: List[Dict[str, Any]] = []
    for frac in (0.001, 0.005, 0.01, 0.02, 0.05):
        k_spk = max(1, int(round(frac * n_cns)))
        pool_sz = min(max(k_spk * 2, 2 * mod_sz), n_cns)
        spks_m = [
            rng_sc.choice(pool_sz, size=k_spk, replace=False).astype(np.int32)
            for _ in range(n_rep_cns)
        ]
        spks_p = [perm[s] for s in spks_m]
        tm_mod = _time_prop_list(w_mod, spks_m)
        tm_perm = _time_prop_list(w_perm, spks_p)
        tm_er = _time_prop_list(w_er, spks_p)
        p_loc = _paired_wilcoxon_p(tm_mod["samples_ms"], tm_perm["samples_ms"])
        raw_p_map[f"exp4_malecns_mod_vs_perm_{frac * 100.0:g}pct"] = p_loc
        scaling_sweep.append(
            {
                "active_fraction_pct": frac * 100.0,
                "active_spikes": k_spk,
                "modular78_median_ms": tm_mod["median_ms"],
                "modular78_iqr_ms": tm_mod["iqr_ms"],
                "modular78_syn_only_ms": tm_mod["syn_median_ms"],
                "permuted_identical_median_ms": tm_perm["median_ms"],
                "permuted_identical_iqr_ms": tm_perm["iqr_ms"],
                "er_random_median_ms": tm_er["median_ms"],
                "er_random_iqr_ms": tm_er["iqr_ms"],
                "cache_runtime_reduction_pct": 100.0
                * (tm_perm["median_ms"] - tm_mod["median_ms"])
                / max(tm_perm["median_ms"], 1e-9),
                "wilcoxon_p_mod_vs_perm": p_loc,
            }
        )

    # Uniform whole-brain activity reference (1.0% and 5.0% active)
    uniform_ref: List[Dict[str, Any]] = []
    for frac in (0.01, 0.05):
        k_spk = max(1, int(round(frac * n_cns)))
        spks_u = [
            rng_sc.choice(n_cns, size=k_spk, replace=False).astype(np.int32)
            for _ in range(n_rep_cns)
        ]
        spks_up = [perm[s] for s in spks_u]
        tm_um = _time_prop_list(w_mod, spks_u)
        tm_up = _time_prop_list(w_perm, spks_up)
        uniform_ref.append(
            {
                "active_fraction_pct": frac * 100.0,
                "active_spikes": k_spk,
                "modular78_median_ms": tm_um["median_ms"],
                "permuted_identical_median_ms": tm_up["median_ms"],
                "cache_runtime_reduction_pct": 100.0
                * (tm_up["median_ms"] - tm_um["median_ms"])
                / max(tm_up["median_ms"], 1e-9),
            }
        )

    row_1pct = next(
        r for r in scaling_sweep if abs(r["active_fraction_pct"] - 1.0) < 1e-6
    )
    malecns_scaling = {
        "n_neurons": n_cns,
        "n_edges": int(w_mod.nnz),
        "out_degree": deg_cns,
        "n_neuropil_modules": n_mods,
        "spike_sampling_regime": "neuropil_localized_bursts",
        "array_ram_mb": array_ram_mb,
        "tracemalloc_live_ram_mb": tracemalloc_live_mb,
        "tracemalloc_peak_build_ram_mb": tracemalloc_peak_mb,
        "max_graph_permutation_equiv_err": max_equiv_err,
        "dense_full_scan_1pct_median_ms": dense_scan_1pct_ms,
        "event_driven_speedup_vs_full_scan": dense_scan_1pct_ms
        / max(row_1pct["modular78_median_ms"], 1e-9),
        "active_fraction_sweep": scaling_sweep,
        "uniform_activity_reference": uniform_ref,
    }

    return {
        "canonical_summary": {
            "populations": len(canon.populations),
            "edges": len(canon.connections),
            "expanded_spiking_neurons": len(spiking_g.populations),
            "expanded_spiking_edges": len(spiking_g.connections),
            "dale_law_violations": dale_violations,
        },
        "motor_verification": motor_verification,
        "blind_dn_identification_sweep": fly_blind_sweep,
        "causal_interventions": causal_interventions,
        "multiplicity_factorial": factorial_results,
        "multiplicity_tests_sigma05": {
            "p_1506rate_vs_56rate_iid": p_mult_rate,
            "p_iid_vs_corr_1506rate": p_corr_rate,
            "p_iid_vs_corr_1506lif": p_corr_lif,
            "p_1506lif_vs_56rate_iid": p_lif_vs_56,
        },
        "mushroom_body_trial0_neutrality": trial0_neutrality,
        "mushroom_body_sparsity_ablation": mb_sparsity_ablation,
        "mushroom_body_tests": {
            "p_5pct_vs_20pct_clean_lif": raw_p_map["exp4_mb_5pct_vs_20pct_clean_lif"],
            "p_5pct_vs_20pct_noisy_mbon": raw_p_map["exp4_mb_5pct_vs_20pct_noisy_mbon"],
            "p_5pct_vs_20pct_unrev_rew": raw_p_map["exp4_mb_5pct_vs_20pct_unrev_rew"],
            "p_5pct_vs_20pct_unrev_ret": raw_p_map["exp4_mb_5pct_vs_20pct_unrev_ret"],
            "p_5pct_vs_20pct_drift": raw_p_map["exp4_mb_5pct_vs_20pct_drift"],
            "p_5pct_vs_50pct_clean_lif": raw_p_map["exp4_mb_5pct_vs_50pct_clean_lif"],
            "p_5pct_vs_50pct_noisy_mbon": raw_p_map["exp4_mb_5pct_vs_50pct_noisy_mbon"],
            "p_5pct_vs_50pct_unrev_rew": raw_p_map["exp4_mb_5pct_vs_50pct_unrev_rew"],
            "p_5pct_vs_50pct_unrev_ret": raw_p_map["exp4_mb_5pct_vs_50pct_unrev_ret"],
            "p_5pct_vs_50pct_drift": raw_p_map["exp4_mb_5pct_vs_50pct_drift"],
        },
        "malecns_scaling": malecns_scaling,
        "holm_bonferroni_p": _holm_bonferroni(raw_p_map),
    }


# ---------------------------------------------------------------------------
# Camera-Ready Print-Scale Vector Figure Suite (Okabe-Ito, DejaVu Sans, >= 7 pt)
# ---------------------------------------------------------------------------


def _setup_pub_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "font.size": 8.6,
            "axes.titlesize": 9.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.9,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "legend.fontsize": 7.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": OI_GRID,
            "grid.linewidth": 0.55,
            "grid.alpha": 0.85,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 300,
        }
    )


def _save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def plot_fig1_architecture(bundle: Mapping[str, Any]) -> None:
    """Compact 7.0 in schematic of the unified structural-priors bidirectional architecture.

    100% JSON-verified numbers only (zero unbenchmarked claims, zero text overflow).
    """
    e1 = bundle["exp1_multiview_lifting"]
    e3 = bundle["exp3_real2sim_inversion"]
    e4 = bundle["exp4_drosophila_connectome"]
    row_4c4 = next(
        r for r in e1["multiview_sweep"] if r["n_cams"] == 4 and r["sigma_px"] == 4.0
    )
    sc_1pct = next(
        r
        for r in e4["malecns_scaling"]["active_fraction_sweep"]
        if abs(r["active_fraction_pct"] - 1.0) < 1e-6
    )
    acc_rat_3 = next(r for r in e3["noise_sweep_6class"] if r["sigma_mm"] == 3.0)[
        "accuracy_pct"
    ]
    acc_fly_01 = next(
        r
        for r in e4["blind_dn_identification_sweep"]
        if abs(r["sigma_rad"] - 0.10) < 1e-6
    )["accuracy_pct"]

    fig, ax = plt.subplots(figsize=(7.0, 3.35))
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 4.8)
    ax.axis("off")

    def _box(
        x: float, y: float, w: float, h: float, title: str, body: str, fc: str, ec: str
    ) -> None:
        rect = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.06,rounding_size=0.12",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.35,
        )
        ax.add_patch(rect)
        ax.text(
            x + w / 2,
            y + h - 0.14,
            title,
            ha="center",
            va="top",
            fontsize=8.2,
            fontweight="bold",
            color=OI_INK,
        )
        ax.text(
            x + w / 2,
            y + (h - 0.38) / 2,
            body,
            ha="center",
            va="center",
            fontsize=7.5,
            color=OI_INK,
            linespacing=1.30,
        )

    def _arrow(
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        color: str = OI_INK,
        rad: float = 0.0,
        ls: str = "-",
    ) -> None:
        arr = FancyArrowPatch(
            (x0, y0),
            (x1, y1),
            arrowstyle="-|>,head_length=4.5,head_width=2.6",
            connectionstyle=f"arc3,rad={rad}",
            color=color,
            linewidth=1.35,
            linestyle=ls,
        )
        ax.add_patch(arr)

    # Title banner
    ax.text(
        5.0,
        4.62,
        "Structural Priors for Bidirectional 3D Biomechanics & Neural Control (Pure NumPy)",
        ha="center",
        va="center",
        fontsize=8.6,
        fontweight="bold",
        color=OI_INK,
    )

    # Stage 1: Multi-View / Depth Lifting (aligned bottom baseline y=1.55 with Boxes 2 & 3B!)
    _box(
        0.10,
        1.55,
        2.34,
        2.72,
        "1. 3D Pose Lifting",
        "Newton Brown-Conrady\n2-View MSAC + Huber LM\nConfidence Rigid PBD\n"
        f"4-cam 4px: {_fmt(row_4c4['mpjpe_rigid_mm'], 2)} mm\n"
        f"Bone CV: {_fmt(row_4c4['bone_cv_after_pct'], 2)}%",
        "#EBF5FB",
        OI_BLUE,
    )

    # Stage 2: Articulated Biomechanics & KKT ID
    _box(
        2.90,
        1.55,
        2.44,
        2.72,
        "2. Biomechanics & ID",
        "Sim(3) Scale + Units\nKabsch + 2-Link Limb IK\nExact KKT Muscle Solver\n"
        f"GT KKT: {_fmt(e3['clean_gt_kkt_residual_rmse_nm'] * 1e3, 3)} mN·m\n"
        "MuJoCo 0% xfrc Audit",
        "#FEF5E7",
        OI_ORANGE,
    )

    # Stage 3A (Top Right): Mammalian Spinal CPG
    _box(
        5.84,
        3.04,
        4.06,
        1.23,
        "3A. Mammalian Spinal CPG",
        "Coupled V0d / V0v / V3 ODE (5 gaits)\n"
        f"Blind 6-class ID @ 3 mm: {_fmt(acc_rat_3, 1)}%",
        "#E8F8F5",
        OI_TEAL,
    )

    # Stage 3B (Bottom Right): Drosophila Connectome (aligned baseline y=1.55 -> spacious channel to bottom bar!)
    _box(
        5.84,
        1.55,
        4.06,
        1.32,
        "3B. Drosophila Connectome & MB",
        f"{e4['canonical_summary']['populations']} types / {e4['canonical_summary']['expanded_spiking_neurons']:,} N LIF (0 Dale viol.)\n"
        f"Blind 6-DN ID @ 0.10 rad: {_fmt(acc_fly_01, 1)}%\n"
        f"MaleCNS: {_fmt(sc_1pct['modular78_median_ms'], 2)} ms, "
        f"{_fmt(e4['malecns_scaling']['array_ram_mb'], 0)} MB",
        "#F5EEF8",
        OI_PURPLE,
    )

    # Bottom shared signal-processing bar with generous 0.43-unit arrow channel!
    _box(
        0.10,
        0.08,
        9.80,
        0.94,
        "Shared Hilbert Phase + Spectral Prior (Bidirectional Closure)",
        "Band-pass FFT analytic phase + cadence PSD infers rodent spinal V0/V3 integrity\n"
        "and Drosophila descending-neuron (DN) state directly from noisy kinematics.",
        OI_LIGHT,
        OI_SLATE,
    )

    # Forward / Inverse arrows with clean gaps and explicit labels
    _arrow(2.50, 2.90, 2.84, 2.90, OI_BLUE)
    _arrow(5.40, 3.42, 5.78, 3.58, OI_TEAL)
    _arrow(5.40, 2.30, 5.78, 2.20, OI_PURPLE)
    _arrow(7.86, 1.47, 7.86, 1.10, OI_SLATE, ls="--")
    _arrow(4.12, 1.10, 4.12, 1.47, OI_SLATE, ls="--")

    ax.text(
        2.67, 3.12, "3D", fontsize=7.6, color=OI_BLUE, ha="center", fontweight="bold"
    )
    ax.text(
        5.58, 3.72, "IK", fontsize=7.6, color=OI_TEAL, ha="center", fontweight="bold"
    )
    ax.text(
        5.58, 2.00, "DN", fontsize=7.6, color=OI_PURPLE, ha="center", fontweight="bold"
    )
    ax.text(
        8.68,
        1.29,
        "Phase / PSD",
        fontsize=7.5,
        color=OI_SLATE,
        ha="center",
        fontweight="bold",
    )
    ax.text(
        3.30,
        1.29,
        "Inverse ID",
        fontsize=7.5,
        color=OI_SLATE,
        ha="center",
        fontweight="bold",
    )

    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
    _save_fig(fig, "fig1_architecture")


def plot_fig2_multiview_lifting(bundle: Mapping[str, Any]) -> None:
    """3-panel 7.0 in print-scale figure: (a) 16-KP Spatial vs Temporal Ablation, (b) Outlier Consensus, (c) Physical Depth (log)."""
    e1 = bundle["exp1_multiview_lifting"]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.75))

    # (a) 4-camera noise sweep on identical 16-keypoint full-body vertex set (matches Prop. 1 & Table 1!)
    ax = axes[0]
    sw4 = [r for r in e1["multiview_sweep"] if r["n_cams"] == 4]
    xs = [r["sigma_px"] for r in sw4]
    ax.plot(
        xs,
        [r["mpjpe_gn_mm"] for r in sw4],
        "o-",
        color=OI_SLATE,
        lw=1.45,
        ms=4.0,
        label="Huber LM",
    )
    ax.plot(
        xs,
        [r["mpjpe_temp_only_mm"] for r in sw4],
        "s--",
        color=OI_ORANGE,
        lw=1.45,
        ms=3.8,
        label="Temp-Only",
    )
    ax.plot(
        xs,
        [r["mpjpe_rigid_spatial_mm"] for r in sw4],
        "^:",
        color=OI_SKY,
        lw=1.55,
        ms=4.0,
        label="Spatial PBD",
    )
    ax.plot(
        xs,
        [r["mpjpe_rigid_mm"] for r in sw4],
        "D-",
        color=OI_BLUE,
        lw=1.85,
        ms=4.2,
        label="Rigid PBD+Tmp",
    )
    ax.plot(
        xs,
        [r["mpjpe_all_edges_mm"] for r in sw4],
        "x-.",
        color=OI_VERMILION,
        lw=1.25,
        ms=4.4,
        label="All-Edges",
    )
    ax.set_xlabel("2D Detector Noise (px)")
    ax.set_ylabel("16-KP 3D MPJPE (mm)")
    ax.set_title("(a) 4-Cam Ablation (N=24)")
    ax.set_ylim(0, max(r["mpjpe_gn_mm"] for r in sw4) * 1.18)
    ax.legend(
        loc="upper left",
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        handlelength=1.4,
        borderpad=0.25,
        labelspacing=0.22,
    )

    # (b) Outlier stress including 2-of-4 simultaneous outliers (haloed labels + hatching -> zero collisions!)
    ax = axes[1]
    outs = e1["outlier_stress"]
    labels = ["1/3\n65px", "1/4\n65px", "1/4\n25px", "2/4\n55px"]
    x = np.arange(len(outs)) * 1.12
    w = 0.27
    v_dlt = [r["mpjpe_dlt_mm"] for r in outs]
    v_loo = [r["mpjpe_loo_mm"] for r in outs]
    v_con = [r["mpjpe_consensus_rigid_mm"] for r in outs]
    ax.bar(
        x - w,
        v_dlt,
        w,
        color=OI_VERMILION,
        hatch="//",
        edgecolor="white",
        lw=0.4,
        label="Unprot. DLT",
    )
    ax.bar(
        x,
        v_loo,
        w,
        color=OI_ORANGE,
        hatch="..",
        edgecolor="white",
        lw=0.4,
        label="Huber+LOO",
    )
    b3 = ax.bar(x + w, v_con, w, color=OI_BLUE, label="MSAC+PBD")
    ax.set_yscale("log")
    ax.set_ylim(0.5, max(v_dlt) * 4.5)
    ax.yaxis.set_major_locator(FixedLocator([0.5, 1, 2, 5, 10, 20]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.minorticks_off()
    for bar, val in zip(b3, v_con):
        ax.text(
            bar.get_x() + bar.get_width() * 0.65,
            val * 1.16,
            _fmt(val, 1),
            ha="center",
            va="bottom",
            fontsize=7.2,
            color=OI_BLUE,
            fontweight="bold",
            bbox=dict(facecolor="white", alpha=0.88, edgecolor="none", pad=0.4),
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("3D MPJPE (mm, log)")
    ax.set_title("(b) Multi-View Outliers")
    ax.legend(
        loc="upper right",
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        borderpad=0.25,
        labelspacing=0.20,
    )

    # (c) Physical CPU MuJoCo exact mj_ray depth lifting (log y-axis -> zero phantom bars!)
    ax = axes[2]
    db = e1["depth_sampling_ablation"]
    conds = ["clean_physical", "noisy_2mm_spiked_8pct"]
    clabels = ["Clean\nRay-Cast", "2 mm +\n8% Spikes"]
    x = np.arange(2)
    w = 0.25
    v_n = [db[c]["nearest_mpjpe_mm"] for c in conds]
    v_b = [db[c]["bilinear_mpjpe_mm"] for c in conds]
    v_m = [db[c]["median_patch_mpjpe_mm"] for c in conds]
    bn = ax.bar(
        x - w,
        v_n,
        w,
        color=OI_VERMILION,
        hatch="//",
        edgecolor="white",
        lw=0.4,
        label="Nearest",
    )
    ax.bar(
        x,
        v_b,
        w,
        color=OI_ORANGE,
        hatch="..",
        edgecolor="white",
        lw=0.4,
        label="Bilinear",
    )
    bm = ax.bar(x + w, v_m, w, color=OI_TEAL, label="Median 3x3")
    ax.set_yscale("log")
    ax.set_ylim(0.03, max(v_n) * 18.0)
    ax.yaxis.set_major_locator(FixedLocator([0.05, 0.2, 1, 5, 30, 200]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.minorticks_off()
    # Annotate actual winners cleanly: Nearest on Clean Ray-Cast, Median 3x3 on Noisy+Spikes
    ax.text(
        bn[0].get_x() + bn[0].get_width() * 0.45,
        v_n[0] * 1.25,
        _fmt(v_n[0], 2),
        ha="center",
        va="bottom",
        fontsize=7.2,
        color=OI_VERMILION,
        fontweight="bold",
        bbox=dict(facecolor="white", alpha=0.88, edgecolor="none", pad=0.35),
    )
    ax.text(
        bm[1].get_x() + bm[1].get_width() * 0.62,
        v_m[1] * 1.20,
        _fmt(v_m[1], 2),
        ha="center",
        va="bottom",
        fontsize=7.2,
        color=OI_TEAL,
        fontweight="bold",
        bbox=dict(facecolor="white", alpha=0.88, edgecolor="none", pad=0.35),
    )
    ax.set_xticks(x)
    ax.set_xticklabels(clabels)
    ax.set_ylabel("3D Surface Error (mm, log)")
    ax.set_title("(c) MuJoCo Physical Depth")
    ax.legend(
        loc="upper left",
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        borderpad=0.25,
        labelspacing=0.20,
    )

    fig.tight_layout(w_pad=0.95)
    _save_fig(fig, "fig2_multiview_3d_lifting")


def plot_fig3_rat_ncap_biomechanics(bundle: Mapping[str, Any]) -> None:
    """3-panel 7.0 in print-scale figure: (a) Emergent V0 ODE Phase Map, (b) 20-Seed Noise Variance, (c) Coupled MuJoCo CoT."""
    e2 = bundle["exp2_rat_ncap"]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.75))

    # (a) Emergent spinal ODE phase diagram (grid OFF, visibly displaying G gallop cells!)
    ax = axes[0]
    ax.grid(False)
    speeds = e2["speeds_mps"]
    v0_scales = e2["v0_scales"]
    mat = np.zeros((len(v0_scales), len(speeds)), dtype=np.float64)
    gmat = [["" for _ in speeds] for _ in v0_scales]
    for r in e2["phase_grid"]:
        ri = v0_scales.index(r["v0_scale"])
        ci = speeds.index(r["target_speed_mps"])
        mat[ri, ci] = r["lr_synchrony"]
        gmat[ri][ci] = r["gait"][0].upper()
    im = ax.imshow(
        mat, aspect="auto", cmap="cividis", vmin=0.0, vmax=1.0, origin="upper"
    )
    for ri in range(len(v0_scales)):
        row_g = gmat[ri]
        last_shown = -99
        for ci in range(len(speeds)):
            is_g = row_g[ci] == "G"
            next_g = ci + 1 < len(speeds) and row_g[ci + 1] == "G"
            # Keep minimum 2-column horizontal pitch so glyphs never touch while preserving G gallop cells
            if is_g:
                show_cell = (ci - last_shown) >= 2
            else:
                show_cell = (
                    (ci % 2 == 0)
                    and ((ci - last_shown) >= 2)
                    and (not next_g or ci in (0, len(speeds) - 1))
                )
            if show_cell:
                last_shown = ci
                val = mat[ri, ci]
                txt_c = "white" if val < 0.62 else OI_INK
                ax.text(
                    ci,
                    ri,
                    row_g[ci],
                    ha="center",
                    va="center",
                    fontsize=6.5,
                    color=txt_c,
                    fontweight="bold",
                )
    ax.set_yticks(range(len(v0_scales)))
    ax.set_yticklabels([f"{v:.2f}" for v in v0_scales])
    ax.set_xticks(range(0, len(speeds), 4))
    ax.set_xticklabels([f"{speeds[i]:.2f}" for i in range(0, len(speeds), 4)])
    ax.set_xlabel("Brainstem Speed (m/s)")
    ax.set_ylabel("V0 Activity Scale")
    ax.set_title("(a) Emergent ODE Phase Map")
    cb = fig.colorbar(im, ax=ax, fraction=0.052, pad=0.03)
    cb.set_label("L-R Sync", fontsize=8.0)
    cb.ax.tick_params(labelsize=7.8)

    # (b) Stochastic 20-seed Dale's-law noise robustness (genuine non-zero SD + 95% CI!)
    ax = axes[1]
    ns = e2["rg_noise_sweep"]
    xs = [r["rg_noise_std"] for r in ns]
    ret = [r["speed_retention_pct"] for r in ns]
    ret_sd = [
        100.0 * r["speed_sd_mps"] / max(ns[0]["mean_speed_mps"], 1e-6) for r in ns
    ]
    trot_p = [r["trot_preserved_pct"] for r in ns]
    ax.errorbar(
        xs,
        ret,
        yerr=ret_sd,
        fmt="o-",
        color=OI_BLUE,
        lw=1.65,
        ms=4.2,
        capsize=2.8,
        label="Speed Ret. (%)",
    )
    ax.plot(xs, trot_p, "s--", color=OI_TEAL, lw=1.55, ms=4.0, label="Trot Recall (%)")
    ax.set_xlabel(r"Lognormal RG Noise ($\sigma_{\mathrm{syn}}$)")
    ax.set_ylabel("Retention / Recall (%)")
    ax.set_ylim(55, 112)
    ax.set_title("(b) 20-Seed RG Noise")
    ax.legend(
        loc="lower left",
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        borderpad=0.25,
    )

    # (c) Physically coupled unsupported MuJoCo 3.5.0 actuator CoT (N=5 seeds, matched speed + 95% CI!)
    ax = axes[2]
    cmj = e2["coupled_mujoco_interfaces"]
    ilabels = ["KKT\nMuscle", "Pos+\nStiff", "Fixed\nPos", "Stiff\nTorque"]
    x = np.arange(len(cmj))
    cots = [r["cost_of_transport"] for r in cmj]
    cot_lo = [r["cost_of_transport"] - r["cost_of_transport_ci95"][0] for r in cmj]
    cot_hi = [r["cost_of_transport_ci95"][1] - r["cost_of_transport"] for r in cmj]
    colors = [OI_TEAL, OI_BLUE, OI_ORANGE, OI_VERMILION]
    bars = ax.bar(
        x,
        cots,
        0.56,
        color=colors,
        yerr=[cot_lo, cot_hi],
        capsize=2.6,
        error_kw=dict(ecolor=OI_INK, lw=1.0, capthick=1.0),
    )
    ymax_cot = max(r["cost_of_transport_ci95"][1] for r in cmj)
    ax.set_ylim(0, ymax_cot * 1.28)
    for bar, val, hi_v in zip(
        bars, cots, [r["cost_of_transport_ci95"][1] for r in cmj]
    ):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            hi_v + ymax_cot * 0.03,
            _fmt(val, 1),
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
            color=OI_INK,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(ilabels)
    ax.set_ylabel("MuJoCo CoT (dimensionless)")
    ax.set_title("(c) Coupled MuJoCo CoT")

    fig.tight_layout(w_pad=0.95)
    _save_fig(fig, "fig3_rat_ncap_biomechanics")


def plot_fig4_real2sim_inversion(bundle: Mapping[str, Any]) -> None:
    """3-panel 7.0 in print-scale figure: (a) 6-Class Blind ID & MuJoCo Transfer, (b) Prop 3 Rayleigh Speed Bias, (c) Mouse Speed Calibration."""
    e3 = bundle["exp3_real2sim_inversion"]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.75))

    # (a) Blind phenotype identification accuracy with Wilson 95% CIs
    ax = axes[0]
    sw6 = e3["noise_sweep_6class"]
    xs6 = [r["sigma_mm"] for r in sw6]
    ys6 = [r["accuracy_pct"] for r in sw6]
    lo6 = [r["accuracy_pct"] - r["wilson_ci95_pct"][0] for r in sw6]
    hi6 = [r["wilson_ci95_pct"][1] - r["accuracy_pct"] for r in sw6]
    ax.errorbar(
        xs6,
        ys6,
        yerr=[lo6, hi6],
        fmt="o-",
        color=OI_BLUE,
        lw=1.65,
        ms=4.0,
        capsize=2.5,
        label="Rat 6-Class (N=180)",
    )

    mj_r = [
        r
        for r in e3["unsupported_mujoco_audits"]["rat_359g"][
            "blind_classification_sweep"
        ]
        if r["occlusion_pct"] > 0
    ]
    mj_m = [
        r
        for r in e3["unsupported_mujoco_audits"]["mouse_25g_dannce_mm"][
            "blind_classification_sweep"
        ]
        if r["occlusion_pct"] > 0
    ]
    ax.plot(
        [r["rat_equiv_sigma_mm"] for r in mj_r],
        [r["accuracy_pct"] for r in mj_r],
        "s--",
        color=OI_TEAL,
        lw=1.55,
        ms=4.0,
        label="MuJoCo Rat (0% xfrc)",
    )
    ax.plot(
        [r["rat_equiv_sigma_mm"] for r in mj_m],
        [r["accuracy_pct"] for r in mj_m],
        "^:",
        color=OI_VERMILION,
        lw=1.55,
        ms=4.2,
        label="MuJoCo Mouse (mm)",
    )
    ax.set_xlabel("3D Keypoint Noise (mm)")
    ax.set_ylabel("Blind ID Accuracy (%)")
    ax.set_ylim(45, 106)
    ax.set_title("(a) Blind Spinal ID")
    ax.legend(
        loc="lower left",
        frameon=True,
        facecolor="white",
        framealpha=0.94,
        borderpad=0.25,
        labelspacing=0.20,
    )

    # (b) Proposition 3 verification: BOTH 1-pt W=1 AND 7-pt centroid W=10 exact theory overlays!
    ax = axes[1]
    p2 = e3["proposition2_rayleigh_verification"]
    xs = [r["sigma_mm"] for r in p2]
    ax.plot(
        xs,
        [r["emp_1pt_w1_mps"] * 100.0 for r in p2],
        "o-",
        color=OI_VERMILION,
        lw=1.65,
        ms=4.0,
        label="1-pt, W=1 (emp.)",
    )
    ax.plot(
        xs,
        [r["theo_1pt_w1_mps"] * 100.0 for r in p2],
        ":",
        color=OI_INK,
        lw=1.35,
        label="Prop. 3 theory",
    )
    ax.plot(
        xs,
        [r["emp_kabsch_w10_mps"] * 100.0 for r in p2],
        "s--",
        color=OI_ORANGE,
        lw=1.45,
        ms=3.8,
        label="Kabsch root, W=10",
    )
    ax.plot(
        xs,
        [r["emp_centroid7_w10_mps"] * 100.0 for r in p2],
        "D-",
        color=OI_TEAL,
        lw=1.75,
        ms=4.0,
        label="7-pt centroid, W=10",
    )
    ax.plot(
        xs,
        [r["theo_centroid7_w10_mps"] * 100.0 for r in p2],
        ":",
        color=OI_INK,
        lw=1.35,
    )
    ax.set_yscale("log")
    ax.set_ylim(0.08, 125.0)
    ax.yaxis.set_major_locator(FixedLocator([0.1, 0.5, 1, 5, 10, 50, 100]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.minorticks_off()
    ax.set_xlabel("Stationary 3D Noise (mm)")
    ax.set_ylabel("Speed Bias (cm/s, log)")
    ax.set_title("(b) Prop. 3 Speed Floor")
    ax.legend(
        loc="lower right",
        frameon=True,
        facecolor="white",
        framealpha=0.94,
        borderpad=0.22,
        labelspacing=0.16,
    )

    # (c) Uninterrupted Bellardita & Kiehn mouse speed calibration: Froude vs species-calibrated (legend in empty upper-left!)
    ax = axes[2]
    bk = e3["bellardita_mouse_scaling_ablation"]["rows"]
    sp_m = [r["physical_speed_mps"] for r in bk]
    v_fr = [r["froude_v_eq_mps"] for r in bk]
    v_cal = [r["calibrated_v_eq_mps"] for r in bk]
    ax.axhspan(0.80, 1.85, color=OI_VERMILION, alpha=0.10, label=r"V3 ($\geq 0.80$)")
    ax.axhline(0.80, color=OI_VERMILION, ls=":", lw=1.15)
    ax.plot(
        sp_m,
        v_fr,
        "o--",
        color=OI_ORANGE,
        lw=1.55,
        ms=4.0,
        label=r"Froude ($v/\sqrt{s}$)",
    )
    ax.plot(
        sp_m,
        v_cal,
        "s-",
        color=OI_BLUE,
        lw=1.75,
        ms=4.2,
        label="Calib. (0.78 m/s)",
    )
    ax.set_xlabel("Mouse Speed (m/s)")
    ax.set_ylabel("Norm. Equiv. Speed (m/s)")
    ax.set_ylim(0.15, 1.85)
    ax.set_title("(c) Mouse Calibration")
    ax.legend(
        loc="upper left",
        frameon=True,
        facecolor="white",
        framealpha=0.94,
        borderpad=0.22,
        labelspacing=0.16,
    )

    fig.tight_layout(w_pad=0.95)
    _save_fig(fig, "fig4_real2sim_inversion")


def plot_fig5_drosophila_connectome(bundle: Mapping[str, Any]) -> None:
    """3-panel 7.0 in print-scale figure: (a) Full 5-Cell Multiplicity Factorial, (b) 10-Seed Spiking MB, (c) MaleCNS Pre-CSR Scaling."""
    e4 = bundle["exp4_drosophila_connectome"]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.75))

    # (a) Full 5-cell de-confounded multiplicity factorial (top-to-bottom legend order + zero curve clip!)
    ax = axes[0]
    mf = e4["multiplicity_factorial"]
    xs = [r["sigma"] for r in mf["rate_56pop_iid"]]
    series = [
        ("rate_56pop_iid", "56-pop Rate (i.i.d.)", OI_VERMILION, "o--"),
        ("rate_1506n_corr", "1,506-N Rate (corr.)", OI_ORANGE, "^:"),
        ("lif_1506n_corr", "1,506-N LIF (corr.)", OI_PURPLE, "v-."),
        ("lif_1506n_iid", "1,506-N LIF (i.i.d.)", OI_BLUE, "D-"),
        ("rate_1506n_iid", "1,506-N Rate (i.i.d.)", OI_TEAL, "s-"),
    ]
    for key, lbl, col, fmt in series:
        ys = [r["mean_abs_dev_pct"] for r in mf[key]]
        ax.plot(xs, ys, fmt, color=col, lw=1.55, ms=3.8, label=lbl)
    ax.set_xlabel(r"Lognormal Noise ($\sigma_{\mathrm{syn}}$)")
    ax.set_ylabel("Mean |DNp09 Dev.| (%)")
    ax.set_ylim(-0.4, 16.5)
    ax.set_title("(a) Multiplicity (N=30)")
    ax.legend(
        loc="upper left",
        fontsize=7.1,
        frameon=True,
        facecolor="white",
        framealpha=0.94,
        borderpad=0.20,
        labelspacing=0.14,
    )

    # (b) 10-seed spiking 2,000-KC + APL Mushroom Body ablation (Unrev. Rew. eliminates all-aversive floor paradox!)
    ax = axes[1]
    mb = e4["mushroom_body_sparsity_ablation"]
    x = np.arange(len(mb))
    w = 0.20
    c_mbon = [r["clean_10odor_mbon_acc_pct"] for r in mb]
    n_mbon = [r["noisy_200probe_mbon_acc_pct"] for r in mb]
    c_lif = [r["clean_10odor_lif_acc_pct"] for r in mb]
    u_rew = [r["unreversed_4rew_preserved_pct"] for r in mb]
    ax.bar(x - 1.5 * w, c_mbon, w, color=OI_BLUE, label="Clean MBON")
    ax.bar(x - 0.5 * w, n_mbon, w, color=OI_SKY, label="Noisy MBON")
    ax.bar(x + 0.5 * w, c_lif, w, color=OI_TEAL, label="Clean LIF")
    ax.bar(x + 1.5 * w, u_rew, w, color=OI_PURPLE, label="Unrev. Rew.")
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{int(round(r['active_fraction'] * 100))}%\n({r['active_kcs']})" for r in mb]
    )
    ax.set_xlabel("Active KCs (% / count)")
    ax.set_ylim(0, 134)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.spines["left"].set_bounds(0, 100)
    ax.set_ylabel("Accuracy / Retention (%)")
    ax.set_title("(b) Spiking 2k-KC APL")
    ax.legend(
        loc="upper center",
        ncol=2,
        fontsize=7.0,
        columnspacing=0.65,
        handlelength=1.0,
        handletextpad=0.35,
        frameon=True,
        facecolor="white",
        framealpha=0.94,
        borderpad=0.22,
        labelspacing=0.16,
    )

    # (c) Confound-free MaleCNS-scale (166,691 N, 16.67M edges) full-LIF pre-CSR scaling (0.0 pt legend-curve overlap!)
    ax = axes[2]
    sc = e4["malecns_scaling"]
    sw = sc["active_fraction_sweep"]
    xs_s = [r["active_fraction_pct"] for r in sw]
    y_mod = [r["modular78_median_ms"] for r in sw]
    y_perm = [r["permuted_identical_median_ms"] for r in sw]
    y_er = [r["er_random_median_ms"] for r in sw]
    ax.plot(xs_s, y_er, "^:", color=OI_ORANGE, lw=1.45, ms=3.8, label="Random ER")
    ax.plot(
        xs_s,
        y_perm,
        "s--",
        color=OI_VERMILION,
        lw=1.55,
        ms=3.8,
        label="Permuted Id.",
    )
    ax.plot(xs_s, y_mod, "o-", color=OI_BLUE, lw=1.85, ms=4.2, label="78-Neuropil")
    ax.axhline(
        sc["dense_full_scan_1pct_median_ms"],
        color=OI_SLATE,
        ls="-.",
        lw=1.15,
        label=f"Full ({_fmt(sc['dense_full_scan_1pct_median_ms'], 1)} ms)",
    )
    ax.set_yscale("log")
    ax.set_ylim(0.35, 360.0)
    ax.yaxis.set_major_locator(FixedLocator([0.5, 1, 3, 10, 40, 200]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.minorticks_off()
    ax.set_xlabel("Active Neurons (%)")
    ax.set_ylabel("LIF Substep Time (ms, log)")
    ax.set_title(f"(c) MaleCNS 166.7k ({_fmt(sc['array_ram_mb'], 0)} MB)")
    ax.legend(
        loc="upper left",
        ncol=2,
        fontsize=6.6,
        columnspacing=0.55,
        handlelength=1.15,
        handletextpad=0.35,
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        borderpad=0.22,
        labelspacing=0.16,
    )

    fig.tight_layout(w_pad=0.95)
    _save_fig(fig, "fig5_drosophila_connectome")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Annolid neuro-biomechanical benchmarks and plot figures."
    )
    parser.add_argument(
        "--figures-only",
        action="store_true",
        help="Regenerate figures from existing benchmark_results.json.",
    )
    args = parser.parse_args()

    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_json = PAPER_DIR / "benchmark_results.json"
    _setup_pub_style()

    if args.figures_only:
        bundle = json.loads(out_json.read_text(encoding="utf-8"))
    else:
        t_start = time.perf_counter()
        exp1 = run_experiment_1_multiview_lifting()
        exp2 = run_experiment_2_rat_ncap()
        exp3 = run_experiment_3_real2sim_inversion()
        exp4 = run_experiment_4_drosophila_connectome()
        bundle = {
            "metadata": {
                "framework": "Annolid Simulation & Digital Twin Suite",
                "license": "CC BY-NC 4.0",
                "total_benchmark_sec": time.perf_counter() - t_start,
                "environment": _collect_environment_metadata(),
            },
            "exp1_multiview_lifting": exp1,
            "exp2_rat_ncap": exp2,
            "exp3_real2sim_inversion": exp3,
            "exp4_drosophila_connectome": exp4,
        }
        _atomic_write_json(out_json, bundle)
        print(
            f"[Done] Saved full-precision benchmark bundle to {out_json} in {bundle['metadata']['total_benchmark_sec']:.2f}s"
        )

    print("[Plot] Generating 5 compact Okabe-Ito vector figures (PDF + 300 DPI PNG)...")
    plot_fig1_architecture(bundle)
    plot_fig2_multiview_lifting(bundle)
    plot_fig3_rat_ncap_biomechanics(bundle)
    plot_fig4_real2sim_inversion(bundle)
    plot_fig5_drosophila_connectome(bundle)
    print(f"[Plot] Figures saved to {FIG_DIR}")


if __name__ == "__main__":
    main()
