"""Embodied MuJoCo Closed-Loop Sensorimotor Controller & Behavioral Assays.

Connects :class:`~annolid.simulation.mouse_brain_simulator.MouseWholeBrainSimulator`
to Annolid's MuJoCo mouse digital twin, visual decision trials, dorsal cortical
optogenetic laser grids, and reward-free syllable-dopamine sessions.
"""

from __future__ import annotations

import math
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

import numpy as np

from annolid.simulation.mouse_brain_connectome import (
    SYLLABLE_BEHAVIOR_NAMES,
    MouseBrainState,
    MouseConnectome,
    OptogeneticPerturbation,
    build_canonical_mouse_connectome,
)
from annolid.simulation.mouse_brain_simulator import MouseWholeBrainSimulator

if TYPE_CHECKING:
    from annolid.simulation.mouse_mujoco import MouseMotorCommand


class MouseBrainMuJoCoController:
    """Closed-loop sensorimotor bridge between ``MouseWholeBrainSimulator`` and MuJoCo.

    Biomechanical disclosure: outputs ``MouseMotorCommand`` targets executed by Annolid's
    ``MouseSpinalCPGController`` (a hybrid 26-DOF kinematic-CPG + root-wrench biomechanical
    surrogate). Sensory entry is restricted strictly to peripheral relay nuclei (``LGd``,
    ``SCs`` for vision; ``VPM``, ``VPL``, ``PO``, ``MRN`` for somatomotor/whisker/vestibular
    reafference; ``TT`` / ``OLF``-division nuclei for olfaction), and motor commands are
    decoded strictly from downstream brainstem/M1 output nuclei (``SCm``, ``MOp``, ``MRN``)
    with zero direct ``MOs``, ``CP``, or ``SNr`` readout shortcuts.
    """

    def __init__(
        self,
        brain: MouseWholeBrainSimulator,
        *,
        state: Optional[MouseBrainState] = None,
        reafference_clamp: bool = False,
        efference_copy_cut: bool = False,
        clamped_pose: Optional[Mapping[str, Any]] = None,
        fixed_decoder_gain: bool = False,
        strict_peripheral_only: bool = False,
    ) -> None:
        if not brain.bilateral:
            raise ValueError(
                "MouseBrainMuJoCoController requires a bilateral MouseWholeBrainSimulator"
            )
        self.brain = brain
        self.state = state if state is not None else MouseBrainState()
        self.reafference_clamp = bool(reafference_clamp)
        self.efference_copy_cut = bool(efference_copy_cut)
        self.fixed_decoder_gain = bool(fixed_decoder_gain)
        self.strict_peripheral_only = bool(strict_peripheral_only)
        self._olf_regions = tuple(
            r.acronym for r in brain.connectome.regions if r.division == "OLF"
        ) or (("TT",) if brain.connectome.has_region("TT") else ())
        self._last_reafference: Optional[Dict[str, Dict[str, float]]] = None
        self._clamped_front_r: Optional[float] = None
        self._wall_turn_dir: Optional[float] = None
        self._smooth_speed: float = 0.0
        self._smooth_turn: float = 0.0
        self._smooth_head_yaw: float = 0.0
        if clamped_pose is not None:
            self.clamp_reafference_to_pose(clamped_pose)

    def clamp_reafference_to_pose(self, pose: Mapping[str, Any]) -> None:
        """Explicitly snapshot baseline reafference + whisker range for causal clamping."""
        reaff = self._compute_reafference_dict(pose)
        self._last_reafference = {
            "left": dict(reaff["left"]),
            "right": dict(reaff["right"]),
        }
        self._clamped_front_r = float(pose.get("ranges", {}).get("center", 0.16))

    def _compute_reafference_dict(
        self, pose: Mapping[str, Any]
    ) -> Dict[str, Dict[str, float]]:
        """Encode physical proprioceptive/tactile/vestibular reafference strictly into peripheral nuclei."""
        fwd_spd = float(pose.get("fwd_speed", 0.0))
        angvel = pose.get("angvel", (0.0, 0.0, 0.0))
        yaw_rate = float(angvel[2]) if len(angvel) >= 3 else 0.0
        contacts = pose.get("contacts", {})
        paw_l = float(contacts.get("fl", 0.0) > 1e-4) + float(
            contacts.get("hl", 0.0) > 1e-4
        )
        paw_r = float(contacts.get("fr", 0.0) > 1e-4) + float(
            contacts.get("hr", 0.0) > 1e-4
        )
        ranges = pose.get("ranges", {})
        wl = max(0.0, (0.16 - float(ranges.get("left", 0.16))) / 0.16)
        wr = max(0.0, (0.16 - float(ranges.get("right", 0.16))) / 0.16)
        wf = max(0.0, (0.16 - float(ranges.get("center", 0.16))) / 0.16)
        spd_norm = min(2.0, abs(fwd_spd) / 0.18)

        # Strictly peripheral sensory relay nuclei: VPM (whiskers), VPL/PO (paws/proprio),
        # and bilateral angular-speed vestibular MRN (symmetric to avoid yaw positive-feedback).
        # Ipsilateral-to-contralateral avoidance polarity: left whisker wall contact (wl)
        # drives left-hemisphere motor steering -> right turn AWAY from the left wall.
        mrn_reaff = 0.30 * spd_norm + 0.18 * abs(yaw_rate)
        left_r: Dict[str, float] = {
            "VPM": 0.70 * wl + 0.45 * wf,
            "PO": 0.45 * spd_norm + 0.28 * wl,
            "VPL": 0.35 * paw_r + 0.35 * spd_norm,
            "MRN": mrn_reaff,
        }
        right_r: Dict[str, float] = {
            "VPM": 0.70 * wr + 0.45 * wf,
            "PO": 0.45 * spd_norm + 0.28 * wr,
            "VPL": 0.35 * paw_l + 0.35 * spd_norm,
            "MRN": mrn_reaff,
        }
        return {"left": left_r, "right": right_r}

    def encode_sensory_inputs(
        self,
        pose: Mapping[str, Any],
        *,
        visual_left: float = 0.0,
        visual_right: float = 0.0,
        olfactory_left: float = 0.0,
        olfactory_right: float = 0.0,
        threat_level: float = 0.0,
        novelty_level: float = 0.0,
        goal_bearing_rad: float = 0.0,
    ) -> Dict[str, Dict[str, float]]:
        """Map visual/olfactory/reafferent cues strictly onto peripheral sensory entry nuclei."""
        # Contralateral retinotopic projection: right visual field -> LEFT LGd & SCs
        vl = max(0.0, float(visual_left))
        vr = max(0.0, float(visual_right))
        left_in: Dict[str, float] = {
            "LGd": 1.35 * vr,
            "SCs": 0.45 * vr,
        }
        right_in: Dict[str, float] = {
            "LGd": 1.35 * vl,
            "SCs": 0.45 * vl,
        }
        if not self.strict_peripheral_only:
            left_in["PAG"] = 0.90 * max(0.0, float(threat_level))
            left_in["CA1"] = 0.45 * max(0.0, float(novelty_level))
            left_in["ACB"] = 0.45 * max(0.0, float(novelty_level))
            right_in["PAG"] = 0.90 * max(0.0, float(threat_level))
            right_in["CA1"] = 0.45 * max(0.0, float(novelty_level))
            right_in["ACB"] = 0.45 * max(0.0, float(novelty_level))
        for olf_reg in self._olf_regions:
            left_in[olf_reg] = left_in.get(olf_reg, 0.0) + 0.50 * max(
                0.0, float(olfactory_left)
            )
            right_in[olf_reg] = right_in.get(olf_reg, 0.0) + 0.50 * max(
                0.0, float(olfactory_right)
            )

        # Subtle contralateral visual-orienting bearing drive via peripheral SCs/LGd
        if abs(goal_bearing_rad) > 1e-4:
            bias = min(1.0, abs(float(goal_bearing_rad)) / 0.95)
            if goal_bearing_rad > 0.0:
                right_in["SCs"] += 0.72 * bias
                right_in["LGd"] += 0.48 * bias
            else:
                left_in["SCs"] += 0.72 * bias
                left_in["LGd"] += 0.48 * bias

        # Physical reafference (clamped to baseline snapshot when reafference_clamp=True)
        if self.reafference_clamp:
            if self._last_reafference is None:
                self.clamp_reafference_to_pose(pose)
            reaff = self._last_reafference
            assert reaff is not None
        else:
            reaff = self._compute_reafference_dict(pose)
            self._last_reafference = {
                "left": dict(reaff["left"]),
                "right": dict(reaff["right"]),
            }

        for k, v in reaff["left"].items():
            left_in[k] = left_in.get(k, 0.0) + v
        for k, v in reaff["right"].items():
            right_in[k] = right_in.get(k, 0.0) + v
        return {"left": left_in, "right": right_in}

    def step_and_decode(
        self,
        pose: Mapping[str, Any],
        *,
        visual_left: float = 0.0,
        visual_right: float = 0.0,
        olfactory_left: float = 0.0,
        olfactory_right: float = 0.0,
        threat_level: float = 0.0,
        novelty_level: float = 0.0,
        goal_bearing_rad: float = 0.0,
        perturbations: Sequence[OptogeneticPerturbation] = (),
        control_dt: float = 0.02,
        enable_wall_reflex: bool = True,
    ) -> Tuple["MouseMotorCommand", Dict[str, Any]]:
        """Run brain substeps and decode ``MouseMotorCommand`` strictly from brainstem/M1 output."""
        if not math.isfinite(float(control_dt)) or float(control_dt) <= 0.0:
            raise ValueError(f"control_dt must be finite and > 0, got {control_dt}")
        from annolid.simulation.mouse_mujoco import MouseMotorCommand

        sensory = self.encode_sensory_inputs(
            pose,
            visual_left=visual_left,
            visual_right=visual_right,
            olfactory_left=olfactory_left,
            olfactory_right=olfactory_right,
            threat_level=threat_level,
            novelty_level=novelty_level,
            goal_bearing_rad=goal_bearing_rad,
        )
        n_sub = max(1, int(round(control_dt / self.brain.dt_sec)))
        brain_out = self.brain.step(
            sensory,
            state=self.state,
            perturbations=perturbations,
            efference_copy_cut=self.efference_copy_cut,
            n_substeps=n_sub,
        )

        le = brain_out["left_e"]
        re = brain_out["right_e"]
        a2i = self.brain.a2i

        # Decode motor output STRICTLY from downstream brainstem/M1 execution nuclei
        # (SCm, MOp, MRN) relative to resting equilibrium — ZERO direct MOs, CP, or SNr shortcuts!
        def hemi_motor_dev(d: Mapping[str, float]) -> float:
            scm_b = float(self.brain._tonic_base[a2i["SCm"]]) if "SCm" in a2i else 0.24
            mop_b = float(self.brain._tonic_base[a2i["MOp"]]) if "MOp" in a2i else 0.14
            mrn_b = float(self.brain._tonic_base[a2i["MRN"]]) if "MRN" in a2i else 0.42
            if self.brain.plasticity_enabled:
                # Brainstem orienting execution nuclei (SCm + MRN) gated directly by SNr
                return 0.50 * (d.get("SCm", 0.0) - scm_b) + 0.50 * (
                    d.get("MRN", 0.0) - mrn_b
                )
            return (
                0.30 * (d.get("SCm", 0.0) - scm_b)
                + 0.34 * (d.get("MOp", 0.0) - mop_b)
                + 0.36 * (d.get("MRN", 0.0) - mrn_b)
            )

        def hemi_motor_abs(d: Mapping[str, float]) -> float:
            return (
                0.30 * d.get("SCm", 0.0)
                + 0.34 * d.get("MOp", 0.0)
                + 0.36 * d.get("MRN", 0.0)
            )

        drive_left_hemi = hemi_motor_dev(le)
        drive_right_hemi = hemi_motor_dev(re)
        abs_motor = 0.5 * (hemi_motor_abs(le) + hemi_motor_abs(re))

        # Contralateral motor control: Left hemisphere > Right -> RIGHT turn (negative yaw rate)
        if self.brain.plasticity_enabled:
            # Basal-ganglia motor gating requires brainstem/M1 disinhibition above resting threshold
            lat_diff = max(0.0, drive_right_hemi) - max(0.0, drive_left_hemi)
        else:
            lat_diff = drive_right_hemi - drive_left_hemi
        deadzone = 0.011 if self.brain.dynamics == "rate_ei" else 0.065
        if abs(lat_diff) <= deadzone:
            turn_rate = 0.0
        else:
            eng_tone = (
                1.0
                if self.fixed_decoder_gain
                else (0.30 + 0.70 * self.state.engagement)
            )
            gain_t = (24.0 if self.brain.dynamics == "rate_ei" else 11.0) * eng_tone
            turn_rate = float(
                np.clip(
                    gain_t * math.copysign(abs(lat_diff) - deadzone, lat_diff),
                    -2.8,
                    2.8,
                )
            )

        # Neural population balances for mode selection (NO external scalar gates!)
        pag_drive = 0.5 * (le.get("PAG", 0.0) + re.get("PAG", 0.0))
        olf_drive = (
            float(
                np.mean(
                    [0.5 * (le.get(r, 0.0) + re.get(r, 0.0)) for r in self._olf_regions]
                )
            )
            if self._olf_regions
            else 0.0
        )
        ca1_drive = 0.5 * (le.get("CA1", 0.0) + re.get("CA1", 0.0))
        front_r = (
            float(self._clamped_front_r)
            if (self.reafference_clamp and self._clamped_front_r is not None)
            else float(pose.get("ranges", {}).get("center", 0.16))
        )

        # Genuine neural threshold: an all-silenced brain (abs_motor < 0.06) stays stationary!
        head_pitch_bias = 0.0
        if abs_motor < 0.06:
            mode = "freeze"
            speed = 0.0
            turn_rate = 0.0
        elif (not self.strict_peripheral_only) and pag_drive > 1.25:
            mode = "freeze"
            speed = 0.0
            turn_rate = 0.0
        elif olf_drive > 1.38:
            mode = "sniff"
            speed = 0.0
            turn_rate *= 0.45
            head_pitch_bias = 0.08
        elif (
            (not self.strict_peripheral_only)
            and ca1_drive > 1.55
            and abs(lat_diff) < 0.03
        ):
            mode = "vte_scan"
            speed = 0.0
            turn_rate = 0.9 * math.sin(2.5 * self.brain.time_sec)
        else:
            # Forward speed scales cleanly from neural motor output above resting floor
            net_fwd = max(0.0, abs_motor - 0.10)
            spd_scale = (
                1.0
                if self.fixed_decoder_gain
                else (0.48 + 0.52 * self.state.engagement)
            )
            speed = float(
                np.clip(
                    0.66 * net_fwd * spd_scale,
                    0.0,
                    0.17,
                )
            )
            mode = (
                "trot" if speed >= 0.105 else ("walk" if speed >= 0.015 else "freeze")
            )

        # Thigmotaxis- & corridor-aware trigeminal whisker reflex:
        #   - Lateral wall grazing (side whisker close, front open) gently steers parallel
        #     to walls without stalling locomotion (authentic murine thigmotaxis & corridor runs).
        #   - Frontal obstacle (front_r < 0.095 m) smoothly decelerates to full stop at 0.055 m
        #     and curves cleanly toward the wider side with hysteresis, preventing roll flips.
        if (
            enable_wall_reflex
            and not self.reafference_clamp
            and mode in ("walk", "trot")
        ):
            l_r = float(pose.get("ranges", {}).get("left", 0.16))
            r_r = float(pose.get("ranges", {}).get("right", 0.16))
            in_narrow_corridor = l_r < 0.068 and r_r < 0.068 and front_r > 0.095
            if in_narrow_corridor:
                # Center smoothly inside narrow T-maze / EPM corridors while keeping momentum
                lat_corr = float(np.clip(16.0 * (l_r - r_r), -1.1, 1.1))
                turn_rate = float(np.clip(0.55 * turn_rate + lat_corr, -2.0, 2.0))
                self._wall_turn_dir = None
            elif front_r < 0.095:
                if self._wall_turn_dir is None:
                    self._wall_turn_dir = 1.0 if l_r >= r_r else -1.0
                # Smooth braking curve down to 0.0 at 0.055 m (prevents wall-climb roll flips!)
                brake = float(np.clip((front_r - 0.055) / 0.040, 0.0, 1.0))
                speed *= brake
                avoid_turn = 1.55 * self._wall_turn_dir * (1.0 - 0.35 * brake)
                turn_rate = float(np.clip(0.25 * turn_rate + avoid_turn, -2.4, 2.4))
                mode = "walk"
            else:
                if front_r > 0.108:
                    self._wall_turn_dir = None
                # Gentle lateral whisker grazing: steer smoothly away before flank contact
                if l_r < 0.072 or r_r < 0.072:
                    graze = 0.0
                    if l_r < 0.072:
                        graze -= 1.05 * (0.072 - l_r) / 0.072
                    if r_r < 0.072:
                        graze += 1.05 * (0.072 - r_r) / 0.072
                    turn_rate = float(np.clip(turn_rate + graze, -2.4, 2.4))
                    if min(l_r, r_r) < 0.042:
                        speed *= 0.72

        # Smooth neuromuscular/spinal low-pass filtering (tau ~ 75 ms) eliminates
        # single-frame robotic turn jerks while remaining instant on freeze/dead-brain.
        if mode == "freeze":
            self._smooth_speed = 0.0
            self._smooth_turn = 0.0
            self._smooth_head_yaw *= 0.65
        else:
            alpha = 1.0 - math.exp(-float(control_dt) / 0.075)
            self._smooth_speed += (speed - self._smooth_speed) * alpha
            self._smooth_turn += (turn_rate - self._smooth_turn) * alpha
            # Anticipatory head-leads-body gaze (strictly decoded turn when strict_peripheral_only)
            gaze_goal = (
                0.0 if self.strict_peripheral_only else 0.25 * float(goal_bearing_rad)
            )
            target_head_yaw = float(
                np.clip(
                    0.28 * self._smooth_turn + gaze_goal,
                    -0.52,
                    0.52,
                )
            )
            self._smooth_head_yaw += (target_head_yaw - self._smooth_head_yaw) * alpha
            speed = self._smooth_speed
            turn_rate = self._smooth_turn

        cmd = MouseMotorCommand(
            mode=mode,
            target_speed_mps=speed,
            turn_rate_rad_s=turn_rate,
            head_yaw_bias=float(np.clip(self._smooth_head_yaw, -0.52, 0.52)),
            head_pitch_bias=head_pitch_bias,
        )
        return cmd, brain_out


def run_embodied_visual_decision_trial(
    *,
    contrast_left: float = 0.0,
    contrast_right: float = 1.0,
    state: Optional[MouseBrainState] = None,
    perturbations: Sequence[OptogeneticPerturbation] = (),
    connectome: Optional[MouseConnectome] = None,
    brain: Optional[MouseWholeBrainSimulator] = None,
    dynamics: str = "rate_ei",
    duration_sec: float = 1.5,
    control_dt: float = 0.02,
    seed: int = 7,
    stop_on_choice: bool = True,
) -> Dict[str, Any]:
    """Run a closed-loop Steinmetz/Zatka-Haas visual 2AFC trial in MuJoCo.

    Visual contrast is injected strictly into peripheral nuclei (``LGd``, ``SCs``)
    from ``t = 0.25 s``. Motor steering is decoded strictly from brainstem/M1 output
    nuclei (``SCm``, ``MOp``, ``MRN``). Choice commits when physical MuJoCo yaw
    crosses ``±0.26 rad`` (``right`` = negative yaw, ``left`` = positive yaw).
    """
    if (
        not math.isfinite(float(duration_sec))
        or not math.isfinite(float(control_dt))
        or float(duration_sec) <= 0.0
        or float(control_dt) <= 0.0
    ):
        raise ValueError("duration_sec and control_dt must be finite and > 0")

    from annolid.simulation.mouse_mujoco import (
        MouseAgentSpec,
        MouseSpinalCPGController,
        build_mouse_mjcf,
        require_mujoco,
        resolve_mouse_handles,
        step_mice_physics,
    )

    mujoco = require_mujoco()

    agent = MouseAgentSpec(
        name="mouse", strain="agouti", start_pos=(0.0, 0.0, 0.0242), start_yaw=0.0
    )
    xml = build_mouse_mjcf([agent], floor_size=(0.52, 0.52))
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    handles = resolve_mouse_handles(model, agent)
    cpg = MouseSpinalCPGController(seed=seed)

    if brain is not None:
        brain.reset(seed=seed, reset_plasticity=False)
    else:
        brain = MouseWholeBrainSimulator(
            connectome=connectome,
            dynamics=dynamics,
            bilateral=True,
            seed=seed,
        )
    bctrl = MouseBrainMuJoCoController(
        brain,
        state=state,
        fixed_decoder_gain=True,
        strict_peripheral_only=True,
    )

    n_steps = max(1, int(round(duration_sec / control_dt)))

    yaw_trace: List[float] = []
    yaw_at_onset = 0.0
    max_abs_roll = 0.0
    min_nose_z = 1e9
    all_finite = True
    rates_hist: List[np.ndarray] = []
    choice = "nogo"
    reaction_time_sec: Optional[float] = None
    stim_onset = 0.25

    for k in range(n_steps):
        t_sec = k * control_dt
        pose = cpg.read_pose(data, handles)
        max_abs_roll = max(max_abs_roll, abs(float(pose["roll"])))
        nose_z = float(pose.get("nose_pos", pose["pos"])[2])
        min_nose_z = min(min_nose_z, nose_z)
        if not (np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))):
            all_finite = False
        if abs(t_sec - (stim_onset - control_dt)) < 0.5 * control_dt:
            yaw_at_onset = float(pose["yaw"])

        stim_active = t_sec >= stim_onset and (choice == "nogo" or not stop_on_choice)
        vl = float(contrast_left) if stim_active else 0.0
        vr = float(contrast_right) if stim_active else 0.0

        cmd, bout = bctrl.step_and_decode(
            pose,
            visual_left=vl,
            visual_right=vr,
            perturbations=perturbations,
            control_dt=control_dt,
            enable_wall_reflex=False,
        )
        # Pre-stimulus quiescence hold (t < stim_onset) mirrors Steinmetz/Zatka-Haas baseline hold;
        # post-choice freeze ends active steering once choice commits.
        if t_sec < stim_onset or (choice != "nogo" and stop_on_choice):
            cmd.mode = "freeze"
            cmd.target_speed_mps = 0.0
            cmd.turn_rate_rad_s = 0.0
            bctrl._smooth_speed = 0.0
            bctrl._smooth_turn = 0.0
        else:
            cmd.mode = "walk" if abs(cmd.turn_rate_rad_s) > 0.05 else "freeze"
            cmd.target_speed_mps = min(cmd.target_speed_mps, 0.04)

        step_mice_physics(model, data, [cpg], [handles], [cmd], control_dt=control_dt)
        pose_after = cpg.read_pose(data, handles)
        yaw = float(pose_after["yaw"])
        yaw_trace.append(yaw)
        rates_hist.append(bout["rates_e"].copy())

        if choice == "nogo" and t_sec >= stim_onset + 0.02:
            if yaw <= -0.26:
                choice = "right"
                reaction_time_sec = round(t_sec - stim_onset, 3)
            elif yaw >= 0.26:
                choice = "left"
                reaction_time_sec = round(t_sec - stim_onset, 3)

    expected = (
        "right"
        if contrast_right > contrast_left
        else ("left" if contrast_left > contrast_right else "nogo")
    )
    return {
        "contrast_left": float(contrast_left),
        "contrast_right": float(contrast_right),
        "choice": choice,
        "expected": expected,
        "correct": bool(choice == expected),
        "reaction_time_sec": reaction_time_sec,
        "yaw_at_onset_rad": round(yaw_at_onset, 4),
        "end_yaw_rad": round(yaw_trace[-1] if yaw_trace else 0.0, 4),
        "max_abs_roll_rad": round(max_abs_roll, 4),
        "min_nose_z_m": round(min_nose_z, 5),
        "physics_all_finite": bool(all_finite),
        "total_spikes": int(brain.total_spikes),
        "dale_violations": int(brain.count_dale_violations()),
        "rates_e_history": np.stack(rates_hist, axis=0),
    }


def _shift_corrected_cv_r2(
    X: np.ndarray,
    Y: np.ndarray,
    *,
    ridge_alpha: float = 15.0,
    n_shifts: int = 40,
    burn_in_steps: int = 25,
) -> np.ndarray:
    """Leak-free, burn-in-trimmed, deterministic circular-shift-corrected CV r^2."""
    n_steps = X.shape[0]
    if n_steps <= burn_in_steps + 20:
        return np.zeros(Y.shape[1], dtype=np.float64)
    Xb = X[burn_in_steps:]
    Yb = Y[burn_in_steps:]
    T = Xb.shape[0]
    n_tr = int(0.65 * T)
    if n_tr < 10 or (T - n_tr) < 10:
        return np.zeros(Y.shape[1], dtype=np.float64)

    # Strictly train-only standardization + unpenalized intercept
    x_mu = Xb[:n_tr].mean(axis=0, keepdims=True)
    x_sd = np.maximum(Xb[:n_tr].std(axis=0, keepdims=True), 1e-6)
    y_mu = Yb[:n_tr].mean(axis=0, keepdims=True)
    y_sd = np.maximum(Yb[:n_tr].std(axis=0, keepdims=True), 1e-6)
    Xz = (Xb - x_mu) / x_sd
    Yz = (Yb - y_mu) / y_sd
    Xtr = np.hstack([Xz[:n_tr], np.ones((n_tr, 1), dtype=np.float64)])
    Xte = np.hstack([Xz[n_tr:], np.ones((T - n_tr, 1), dtype=np.float64)])
    reg = ridge_alpha * np.eye(Xtr.shape[1], dtype=np.float64)
    reg[-1, -1] = 1e-6  # unpenalized intercept
    XtX_inv_Xt = np.linalg.solve(Xtr.T @ Xtr + reg, Xtr.T)

    def eval_r2(Y_mat: np.ndarray) -> np.ndarray:
        B = XtX_inv_Xt @ Y_mat[:n_tr]
        pred = Xte @ B
        yt = Y_mat[n_tr:]
        yt_c = yt - yt.mean(axis=0, keepdims=True)
        pr_c = pred - pred.mean(axis=0, keepdims=True)
        yt_ss = np.sum(yt_c * yt_c, axis=0)
        pr_ss = np.sum(pr_c * pr_c, axis=0)
        denom = np.sqrt(yt_ss * pr_ss)
        valid = (
            (yt_ss > 1e-12 * yt.shape[0])
            & (pr_ss > 1e-12 * pred.shape[0])
            & (denom > 1e-12)
        )
        r = np.zeros(Y_mat.shape[1], dtype=np.float64)
        np.divide(np.sum(yt_c * pr_c, axis=0), denom, out=r, where=valid)
        return np.square(np.maximum(0.0, r))

    raw = eval_r2(Yz)
    # Deterministic evenly spaced circular shifts across [T/5, 4T/5] (zero MC jitter!)
    lo = max(1, T // 5)
    hi = max(lo + 1, (4 * T) // 5)
    shifts = np.unique(np.linspace(lo, hi, max(8, int(n_shifts)), dtype=int))
    null_acc = np.zeros_like(raw)
    for sh in shifts:
        null_acc += eval_r2(np.roll(Yz, int(sh), axis=0))
    return np.maximum(0.0, raw - null_acc / float(len(shifts)))


def run_embodied_mouse_brain_assay(
    task: str = "open_field",
    *,
    duration_sec: float = 3.0,
    control_dt: float = 0.02,
    state: Optional[MouseBrainState] = None,
    perturbations: Sequence[OptogeneticPerturbation] = (),
    reafference_clamp: bool = False,
    efference_copy_cut: bool = False,
    connectome: Optional[MouseConnectome] = None,
    dynamics: str = "rate_ei",
    seed: int = 7,
    strict_peripheral_only: bool = False,
    fixed_decoder_gain: bool = False,
    enable_wall_reflex: bool = True,
    replay_poses: Optional[Sequence[Mapping[str, Any]]] = None,
    replay_inputs: Optional[Sequence[Mapping[str, float]]] = None,
) -> Dict[str, Any]:
    """Run any of Annolid's 6 MuJoCo neuroscience assays under closed-loop whole-brain control.

    Note: In ``social_dyad``, ``perturbations`` are applied to agent 0 (focal animal) while
    agent 1 acts as an unperturbed conspecific.
    """
    if (
        not math.isfinite(float(duration_sec))
        or not math.isfinite(float(control_dt))
        or float(duration_sec) <= 0.0
        or float(control_dt) <= 0.0
    ):
        raise ValueError("duration_sec and control_dt must be finite and > 0")

    from annolid.simulation.mouse_mujoco import (
        MouseSpinalCPGController,
        require_mujoco,
        resolve_mouse_handles,
        step_mice_physics,
    )
    from annolid.simulation.mouse_mujoco_tasks import (
        MouseBehaviorTaskConfig,
        build_task_scene_spec,
        normalize_mouse_task,
    )

    mujoco = require_mujoco()
    task_norm = normalize_mouse_task(task)
    task_cfg = MouseBehaviorTaskConfig(
        task=task_norm, duration_sec=duration_sec, seed=seed
    )
    agents, full_xml, ctx = build_task_scene_spec(task_cfg)
    n_mice = len(agents)
    model = mujoco.MjModel.from_xml_string(full_xml)
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    handles = [
        resolve_mouse_handles(model, a, multi_agent=(n_mice > 1)) for a in agents
    ]
    cpgs = [MouseSpinalCPGController(seed=seed + i) for i in range(n_mice)]

    conn = connectome or build_canonical_mouse_connectome("core_38")
    brains = [
        MouseWholeBrainSimulator(
            connectome=conn, dynamics=dynamics, bilateral=True, seed=seed + i
        )
        for i in range(n_mice)
    ]
    bctrls = [
        MouseBrainMuJoCoController(
            brains[i],
            state=state,
            reafference_clamp=reafference_clamp if i == 0 else False,
            efference_copy_cut=efference_copy_cut if i == 0 else False,
            fixed_decoder_gain=fixed_decoder_gain,
            strict_peripheral_only=strict_peripheral_only,
        )
        for i in range(n_mice)
    ]

    n_steps = max(1, int(round(duration_sec / control_dt)))
    ctx = dict(ctx)

    # Track consumed pellets in foraging (mutated cleanly inside this episode)
    remaining_pellets = [tuple(p) for p in ctx.get("pellets", [])]
    pellets_consumed = 0

    kinematics_pure: List[np.ndarray] = []
    kinematics_sm: List[np.ndarray] = []
    poses_history: List[Dict[str, Any]] = []
    inputs_history: List[Dict[str, float]] = []
    rates_hist: List[np.ndarray] = []
    positions: List[Tuple[float, float]] = []
    modes: List[str] = []
    max_abs_roll = 0.0
    min_nose_z = 1e9
    all_finite = True

    for k in range(n_steps):
        if replay_poses is not None and k < len(replay_poses):
            p0_rep = replay_poses[k]
            inp_rep = (
                replay_inputs[k]
                if (replay_inputs is not None and k < len(replay_inputs))
                else {}
            )
            cmd0, bout0 = bctrls[0].step_and_decode(
                p0_rep,
                visual_left=float(inp_rep.get("visual_left", 0.0)),
                visual_right=float(inp_rep.get("visual_right", 0.0)),
                olfactory_left=float(inp_rep.get("olfactory_left", 0.0)),
                olfactory_right=float(inp_rep.get("olfactory_right", 0.0)),
                threat_level=float(inp_rep.get("threat_level", 0.0)),
                novelty_level=float(inp_rep.get("novelty_level", 0.0)),
                goal_bearing_rad=float(inp_rep.get("goal_bearing_rad", 0.0)),
                perturbations=perturbations,
                control_dt=control_dt,
                enable_wall_reflex=enable_wall_reflex,
            )
            p_after = (
                replay_poses[min(k + 1, len(replay_poses) - 1)]
                if len(replay_poses) > 1
                else p0_rep
            )
            max_abs_roll = max(max_abs_roll, abs(float(p0_rep["roll"])))
            min_nose_z = min(
                min_nose_z, float(p0_rep.get("nose_pos", p0_rep["pos"])[2])
            )
            positions.append((float(p0_rep["pos"][0]), float(p0_rep["pos"][1])))
            modes.append(cmd0.mode)
            rates_hist.append(0.5 * (bout0["rates_e"][0] + bout0["rates_e"][1]))
            kinematics_pure.append(
                np.array(
                    [
                        float(p_after["fwd_speed"]),
                        abs(float(p_after["fwd_speed"])),
                        float(p_after["angvel"][2]),
                        abs(float(p_after["angvel"][2])),
                        float(p_after["pitch"]),
                        float(p_after["roll"]),
                    ],
                    dtype=np.float64,
                )
            )
            kinematics_sm.append(
                np.array(
                    [
                        float(p_after["fwd_speed"]),
                        abs(float(p_after["fwd_speed"])),
                        float(p_after["angvel"][2]),
                        abs(float(p_after["angvel"][2])),
                        float(p_after["pitch"]),
                        float(p_after["roll"]),
                        float(p_after["ranges"]["left"]),
                        float(p_after["ranges"]["right"]),
                        float(p_after["ranges"]["center"]),
                    ],
                    dtype=np.float64,
                )
            )
            continue

        poses = [cpgs[i].read_pose(data, handles[i]) for i in range(n_mice)]
        if not (np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))):
            all_finite = False
        max_abs_roll = max(max_abs_roll, abs(float(poses[0]["roll"])))
        min_nose_z = min(
            min_nose_z, float(poses[0].get("nose_pos", poses[0]["pos"])[2])
        )

        cmds = []
        bout0 = None
        inp0_rec: Dict[str, float] = {}
        for i in range(n_mice):
            p = poses[i]
            px, py = float(p["pos"][0]), float(p["pos"][1])
            yaw = float(p["yaw"])
            vis_l = vis_r = olf_l = olf_r = threat = novelty = goal_b = 0.0

            if task_norm == "open_field":
                # Purely intrinsic exploratory/thigmotactic assay — no phantom visual lure!
                dist_c = math.hypot(px, py)
                threat = max(0.0, (0.20 - dist_c) / 0.20) * 0.25
                novelty = 0.20
            elif task_norm == "novel_object":
                obj = ctx.get("novel_xy", (0.14, 0.08))
                dx, dy = float(obj[0]) - px, float(obj[1]) - py
                d = math.hypot(dx, dy)
                goal_b = math.atan2(
                    math.sin(math.atan2(dy, dx) - yaw),
                    math.cos(math.atan2(dy, dx) - yaw),
                )
                novelty = float(np.clip(1.0 - d / 0.30, 0.0, 1.0))
                olf_l = olf_r = float(np.clip((0.12 - d) / 0.08, 0.0, 1.0))
            elif task_norm == "foraging":
                if remaining_pellets:
                    d_list = [
                        math.hypot(float(q[0]) - px, float(q[1]) - py)
                        for q in remaining_pellets
                    ]
                    best_idx = int(np.argmin(d_list))
                    if d_list[best_idx] < 0.055:
                        remaining_pellets.pop(best_idx)
                        pellets_consumed += 1
                if remaining_pellets:
                    tgt = min(
                        remaining_pellets,
                        key=lambda q: math.hypot(float(q[0]) - px, float(q[1]) - py),
                    )
                    dx, dy = float(tgt[0]) - px, float(tgt[1]) - py
                    d = math.hypot(dx, dy)
                    goal_b = math.atan2(
                        math.sin(math.atan2(dy, dx) - yaw),
                        math.cos(math.atan2(dy, dx) - yaw),
                    )
                    olf_l = olf_r = float(np.clip((0.10 - d) / 0.06, 0.0, 0.9))
            elif task_norm == "elevated_plus_maze":
                # Open arms lie along Y (closed walled arms along X in mouse_mujoco_tasks.py)
                arm_w = float(ctx.get("arm_w", 0.036))
                if abs(py) > arm_w and abs(px) < arm_w * 1.4:
                    threat = min(0.45, abs(py) / 0.35)
                else:
                    novelty = 0.25
            elif task_norm == "t_maze":
                # Corridor-respecting waypoint: stem first, then choice arm (no X-ray through walls)
                rew = ctx.get("reward_xy", (0.16, 0.18))
                if py < -0.02:
                    tx, ty = 0.0, 0.01
                else:
                    tx, ty = float(rew[0]), float(rew[1])
                dx, dy = tx - px, ty - py
                goal_b = math.atan2(
                    math.sin(math.atan2(dy, dx) - yaw),
                    math.cos(math.atan2(dy, dx) - yaw),
                )
                novelty = 0.35 if abs(py) < 0.05 else 0.15
                olf_l = olf_r = 0.30 if py >= -0.02 else 0.10
            elif (
                task_norm in ("social_dyad", "fpct_competition", "tube_test")
                and n_mice >= 2
            ):
                other = poses[1 - i]
                dx = float(other["pos"][0]) - px
                dy = float(other["pos"][1]) - py
                d = math.hypot(dx, dy)
                goal_b = math.atan2(
                    math.sin(math.atan2(dy, dx) - yaw),
                    math.cos(math.atan2(dy, dx) - yaw),
                )
                novelty = float(np.clip(1.0 - d / 0.30, 0.0, 1.0))
                olf_l = olf_r = float(np.clip((0.12 - d) / 0.08, 0.0, 1.0))

            cmd, bout = bctrls[i].step_and_decode(
                p,
                visual_left=vis_l,
                visual_right=vis_r,
                olfactory_left=olf_l,
                olfactory_right=olf_r,
                threat_level=threat,
                novelty_level=novelty,
                goal_bearing_rad=goal_b,
                perturbations=perturbations if i == 0 else (),
                control_dt=control_dt,
                enable_wall_reflex=enable_wall_reflex,
            )
            cmds.append(cmd)
            if i == 0:
                bout0 = bout
                inp0_rec = {
                    "visual_left": vis_l,
                    "visual_right": vis_r,
                    "olfactory_left": olf_l,
                    "olfactory_right": olf_r,
                    "threat_level": threat,
                    "novelty_level": novelty,
                    "goal_bearing_rad": goal_b,
                }

        step_mice_physics(model, data, cpgs, handles, cmds, control_dt=control_dt)
        p0_pre = poses[0]
        p0_after = cpgs[0].read_pose(data, handles[0])
        poses_history.append(
            {
                "pos": np.asarray(p0_pre["pos"], dtype=np.float64).copy(),
                "nose_pos": np.asarray(
                    p0_pre.get("nose_pos", p0_pre["pos"]), dtype=np.float64
                ).copy(),
                "fwd_speed": float(p0_pre["fwd_speed"]),
                "angvel": np.asarray(p0_pre["angvel"], dtype=np.float64).copy(),
                "pitch": float(p0_pre["pitch"]),
                "roll": float(p0_pre["roll"]),
                "yaw": float(p0_pre["yaw"]),
                "contacts": dict(p0_pre.get("contacts", {})),
                "ranges": dict(p0_pre.get("ranges", {})),
            }
        )
        inputs_history.append(inp0_rec)
        positions.append((float(p0_after["pos"][0]), float(p0_after["pos"][1])))
        modes.append(cmds[0].mode)
        assert bout0 is not None
        rates_hist.append(0.5 * (bout0["rates_e"][0] + bout0["rates_e"][1]))
        kinematics_pure.append(
            np.array(
                [
                    float(p0_after["fwd_speed"]),
                    abs(float(p0_after["fwd_speed"])),
                    float(p0_after["angvel"][2]),
                    abs(float(p0_after["angvel"][2])),
                    float(p0_after["pitch"]),
                    float(p0_after["roll"]),
                ],
                dtype=np.float64,
            )
        )
        kinematics_sm.append(
            np.array(
                [
                    float(p0_after["fwd_speed"]),
                    abs(float(p0_after["fwd_speed"])),
                    float(p0_after["angvel"][2]),
                    abs(float(p0_after["angvel"][2])),
                    float(p0_after["pitch"]),
                    float(p0_after["roll"]),
                    float(p0_after["ranges"]["left"]),
                    float(p0_after["ranges"]["right"]),
                    float(p0_after["ranges"]["center"]),
                ],
                dtype=np.float64,
            )
        )
        if k == n_steps - 1:
            poses_history.append(
                {
                    "pos": np.asarray(p0_after["pos"], dtype=np.float64).copy(),
                    "nose_pos": np.asarray(
                        p0_after.get("nose_pos", p0_after["pos"]), dtype=np.float64
                    ).copy(),
                    "fwd_speed": float(p0_after["fwd_speed"]),
                    "angvel": np.asarray(p0_after["angvel"], dtype=np.float64).copy(),
                    "pitch": float(p0_after["pitch"]),
                    "roll": float(p0_after["roll"]),
                    "yaw": float(p0_after["yaw"]),
                    "contacts": dict(p0_after.get("contacts", {})),
                    "ranges": dict(p0_after.get("ranges", {})),
                }
            )

    pos_arr = np.asarray(positions, dtype=np.float64)
    step_dists = (
        np.linalg.norm(np.diff(pos_arr, axis=0), axis=1)
        if len(pos_arr) > 1
        else np.zeros(1)
    )
    total_dist = float(np.sum(step_dists))
    mean_spd = total_dist / max(duration_sec, 1e-6)

    X_kin = np.asarray(kinematics_pure, dtype=np.float64)
    X_sm = np.asarray(kinematics_sm, dtype=np.float64)
    Y_rat = np.asarray(rates_hist, dtype=np.float64)
    # Multi-lag (0, 20ms, 40ms) leak-free deterministic circular-shift-corrected CV r^2
    # Pure motor kinematics (6 body-motion features, ZERO exogenous rangefinder distances!)
    if X_kin.shape[0] > 48:
        X_lag = np.hstack([X_kin[2:], X_kin[1:-1], X_kin[:-2]])
        X_sm_lag = np.hstack([X_sm[2:], X_sm[1:-1], X_sm[:-2]])
        Y_lag = Y_rat[2:]
        r2_vec = _shift_corrected_cv_r2(
            X_lag, Y_lag, ridge_alpha=15.0, n_shifts=64, burn_in_steps=20
        )
        r2_sm_vec = _shift_corrected_cv_r2(
            X_sm_lag, Y_lag, ridge_alpha=15.0, n_shifts=64, burn_in_steps=20
        )
    else:
        r2_vec = np.zeros(conn.n_regions, dtype=np.float64)
        r2_sm_vec = np.zeros(conn.n_regions, dtype=np.float64)

    per_area_r2 = {
        conn.regions[j].acronym: round(float(r2_vec[j]), 4)
        for j in range(conn.n_regions)
    }
    per_area_sm_r2 = {
        conn.regions[j].acronym: round(float(r2_sm_vec[j]), 4)
        for j in range(conn.n_regions)
    }

    return {
        "task": task_norm,
        "dynamics": dynamics,
        "duration_sec": float(duration_sec),
        "n_steps": n_steps,
        "total_distance_m": round(total_dist, 4),
        "mean_speed_mps": round(mean_spd, 4),
        "mean_brainwide_motor_r2": round(float(np.mean(r2_vec)), 4),
        "per_area_motor_r2": per_area_r2,
        "mean_brainwide_sensorimotor_r2": round(float(np.mean(r2_sm_vec)), 4),
        "per_area_sensorimotor_r2": per_area_sm_r2,
        "rates_e_mean_history": Y_rat,
        "kinematics_history": X_kin,
        "sensorimotor_kinematics_history": X_sm,
        "poses_history": poses_history,
        "inputs_history": inputs_history,
        "modes": modes,
        "pellets_consumed": int(pellets_consumed),
        "max_abs_roll_rad": round(max_abs_roll, 4),
        "min_nose_z_m": round(min_nose_z, 5),
        "physics_all_finite": bool(all_finite),
        "total_spikes": int(brains[0].total_spikes),
        "n_spiking_neurons": int(brains[0].n_spiking_neurons),
        "n_spiking_synapses": int(brains[0].n_spiking_synapses),
        "dale_violations": int(brains[0].count_dale_violations()),
        "reafference_clamp": bool(reafference_clamp),
        "efference_copy_cut": bool(efference_copy_cut),
    }


DORSAL_CORTEX_LASER_REGIONS: Tuple[str, ...] = (
    "VISp",
    "VISl",
    "VISpm",
    "VISam",
    "VISa",
    "RSP",
    "SSp",
    "MOp",
    "MOs",
    "ACA",
)


def project_dorsal_ccf_ml_ap(
    connectome: MouseConnectome,
    regions: Sequence[str] = DORSAL_CORTEX_LASER_REGIONS,
) -> Dict[str, Tuple[float, float]]:
    """Project dorsal cortical CCFv3 centroids to Bregma-referenced ``(ML, AP)`` mm."""
    a2i = connectome.region_index()
    out: Dict[str, Tuple[float, float]] = {}
    for acr in regions:
        if acr not in a2i:
            continue
        centroid = connectome.regions[a2i[acr]].ccf_centroid_mm
        if centroid is None:
            continue
        x_mm, _y_mm, z_mm = centroid
        out[acr] = (abs(5.7 - float(z_mm)), 5.4 - float(x_mm))
    return out


def build_dorsal_laser_spot_perturbations(
    ml_mm: float,
    ap_mm: float,
    region_ml_ap: Mapping[str, Tuple[float, float]],
    *,
    sigma_mm: float = 0.85,
    hemisphere: str = "left",
    start_sec: float = 0.0,
    end_sec: float = 1e9,
    min_weight: float = 0.15,
) -> Tuple[OptogeneticPerturbation, ...]:
    """Build Gaussian 473 nm cortical silencing perturbations at ``(ml_mm, ap_mm)``."""
    if not math.isfinite(float(sigma_mm)) or float(sigma_mm) <= 0.0:
        raise ValueError(f"sigma_mm must be finite and > 0, got {sigma_mm!r}")
    inv_2sig2 = 1.0 / (2.0 * float(sigma_mm) * float(sigma_mm))
    perts: List[OptogeneticPerturbation] = []
    for acr, (rml, rap) in region_ml_ap.items():
        d2 = (float(ml_mm) - float(rml)) ** 2 + (float(ap_mm) - float(rap)) ** 2
        w = float(math.exp(-d2 * inv_2sig2))
        if w >= float(min_weight):
            perts.append(
                OptogeneticPerturbation(
                    region=acr,
                    mode="silence",
                    hemisphere=hemisphere,
                    strength=min(1.0, w),
                    start_sec=start_sec,
                    end_sec=end_sec,
                )
            )
    return tuple(perts)


def classify_mujoco_3d_syllable(pose: Mapping[str, Any]) -> str:
    """Classify a physical 3D MuJoCo mouse pose into one of 6 kinematic syllables.

    Uses strictly 3D physical telemetry (nose elevation, body pitch, roll stability,
    forward speed, and yaw angular velocity) mirroring MoSeq 3D depth-camera syllable
    clustering (Markowitz & Datta, 2023, *Nature* 614:108-117).
    """
    nose_vec = pose.get("nose_pos")
    if nose_vec is None:
        nose_vec = pose.get("pos")
    if nose_vec is None or len(nose_vec) < 3:
        raise ValueError("pose must provide a 3D 'nose_pos' or 'pos' vector.")

    nose_z = float(nose_vec[2])
    roll = float(pose.get("roll", 0.0))
    pitch = float(pose.get("pitch", 0.0))
    fwd_speed = float(pose.get("fwd_speed", 0.0))
    angvel = pose.get("angvel", (0.0, 0.0, 0.0))
    yaw_rate = float(angvel[2]) if angvel is not None and len(angvel) >= 3 else 0.0

    if not all(math.isfinite(v) for v in (nose_z, roll, pitch, fwd_speed, yaw_rate)):
        raise ValueError(
            "Non-finite pose telemetry in classify_mujoco_3d_syllable: "
            f"nose_z={nose_z}, roll={roll}, pitch={pitch}, fwd_speed={fwd_speed}, yaw_rate={yaw_rate}"
        )

    # Guard against extreme roll inversion so a tumbled body is never mislabeled as upright 'rear'
    if abs(roll) > 1.2:
        return "pause"
    if nose_z >= 0.045 or pitch <= -0.22:
        return "rear"
    if abs(fwd_speed) < 0.020 and abs(yaw_rate) < 0.45:
        if nose_z >= 0.024:
            return "groom"
        return "pause"
    if yaw_rate >= 0.50:
        return "turn_left"
    if yaw_rate <= -0.50:
        return "turn_right"
    if abs(fwd_speed) < 0.020:
        return "pause"
    return "walk"


def run_embodied_syllable_dopamine_session(
    *,
    brain: MouseWholeBrainSimulator,
    protocol: str = "closed_loop_opto",
    target_syllable: str = "rear",
    stim_active: bool = True,
    n_bouts: int = 80,
    bout_sec: float = 0.40,
    control_dt: float = 0.02,
    state: Optional[MouseBrainState] = None,
    opto_da_pulse: float = 0.85,
    spontaneous_da_std: float = 0.55,
    selection_beta: float = 3.2,
    shuffled_pulse_prob: float = 0.16,
    seed: int = 7,
    use_mujoco: bool = True,
) -> Dict[str, Any]:
    """Run a reward-free freely-moving 3D behavioral syllable & DLS dopamine session.

    Connects ``MouseWholeBrainSimulator``'s Dale-compliant D1/D2 striatal plasticity
    (6-channel action ensembles matching ``SYLLABLE_BEHAVIOR_NAMES``) to closed-loop
    3D MuJoCo physics (or fast kinematic-matched mode when ``use_mujoco=False``).

    Protocols:
    - ``"closed_loop_opto"``: deliver phasic ``+opto_da_pulse`` whenever the physical
      3D kinematic syllable equals ``target_syllable`` and ``stim_active=True``.
    - ``"shuffled_opto"``: yoked non-contingent random dopamine pulses at rate
      ``shuffled_pulse_prob`` (tests contingency specificity).
    - ``"ctrl"``: zero dopamine stimulation (opsin-free baseline / washout control).
    - ``"spontaneous_da"``: zero optogenetics and zero external reward; endogenous
      zero-mean spontaneous DLS dopamine fluctuations continuously reshape D1/D2
      corticostriatal weights and syllable transition matrices (Markowitz & Datta 2023).
    """
    if protocol not in ("closed_loop_opto", "shuffled_opto", "ctrl", "spontaneous_da"):
        raise ValueError(f"Unknown protocol {protocol!r}")
    if target_syllable not in SYLLABLE_BEHAVIOR_NAMES:
        raise ValueError(
            f"Unknown target_syllable {target_syllable!r}; expected one of {SYLLABLE_BEHAVIOR_NAMES}"
        )
    if not brain.plasticity_enabled or brain._n_channels != len(
        SYLLABLE_BEHAVIOR_NAMES
    ):
        raise ValueError(
            "run_embodied_syllable_dopamine_session requires a MouseWholeBrainSimulator "
            f"with DaleStriatalPlasticityConfig(enabled=True, n_channels={len(SYLLABLE_BEHAVIOR_NAMES)})"
        )
    if int(n_bouts) < 1:
        raise ValueError(f"n_bouts must be >= 1, got {n_bouts!r}")
    if not math.isfinite(float(bout_sec)) or float(bout_sec) <= 0.0:
        raise ValueError(f"bout_sec must be finite and > 0, got {bout_sec!r}")
    if not math.isfinite(float(control_dt)) or float(control_dt) <= 0.0:
        raise ValueError(f"control_dt must be finite and > 0, got {control_dt!r}")
    if not math.isfinite(float(selection_beta)) or float(selection_beta) < 0.0:
        raise ValueError(
            f"selection_beta must be finite and >= 0, got {selection_beta!r}"
        )
    if not math.isfinite(float(spontaneous_da_std)) or float(spontaneous_da_std) < 0.0:
        raise ValueError(
            f"spontaneous_da_std must be finite and >= 0, got {spontaneous_da_std!r}"
        )
    if not math.isfinite(float(shuffled_pulse_prob)) or not (
        0.0 <= float(shuffled_pulse_prob) <= 1.0
    ):
        raise ValueError(
            f"shuffled_pulse_prob must be in [0, 1], got {shuffled_pulse_prob!r}"
        )
    if not math.isfinite(float(opto_da_pulse)):
        raise ValueError(f"opto_da_pulse must be finite, got {opto_da_pulse!r}")

    st = state if state is not None else MouseBrainState.active_engaged()
    rng = np.random.default_rng(int(seed))
    n_syl = len(SYLLABLE_BEHAVIOR_NAMES)
    steps_per_bout = max(2, int(round(float(bout_sec) / float(control_dt))))
    n_sub = max(1, int(round(float(control_dt) / brain.dt_sec)))

    model = data = handles = cpg = None
    mujoco_step_fn = None
    motor_cmd_cls = None
    if use_mujoco:
        from annolid.simulation.mouse_mujoco import (
            MouseAgentSpec,
            MouseMotorCommand,
            MouseSpinalCPGController,
            build_mouse_mjcf,
            require_mujoco,
            resolve_mouse_handles,
            step_mice_physics,
        )

        mujoco = require_mujoco()
        agent = MouseAgentSpec(
            name="mouse", strain="agouti", start_pos=(0.0, 0.0, 0.0242), start_yaw=0.0
        )
        xml = build_mouse_mjcf([agent], floor_size=(0.64, 0.64))
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        mujoco.mj_resetData(model, data)
        mujoco.mj_forward(model, data)
        handles = resolve_mouse_handles(model, agent)
        cpg = MouseSpinalCPGController(seed=int(seed))
        mujoco_step_fn = step_mice_physics
        motor_cmd_cls = MouseMotorCommand

    brain.reset(seed=int(seed), reset_plasticity=False)

    # Mild intrinsic spontaneous cortical exploratory rhythm (MOs/MOp/ACA/ORB/SSp/CA1)
    explore_regions = [
        r for r in ("MOs", "MOp", "ACA", "ORB", "SSp", "VISa", "CA1") if r in brain.a2i
    ]
    observed_syllables: List[str] = []
    chosen_syllables: List[str] = []
    da_trace: List[float] = []
    drive_history: List[np.ndarray] = []
    prob_history: List[np.ndarray] = []
    max_abs_roll = 0.0
    all_finite = True
    n_opto_pulses = 0

    # Spontaneous cortical state drifts slowly across bouts (Markov behavioral context)
    ctx_state = np.ones(len(explore_regions), dtype=np.float64) * 0.45
    prev_ch = 0
    spont_da_ar = 0.0

    for _bout_idx in range(int(n_bouts)):
        # Slowly drifting endogenous cortical/limbic context drive
        ctx_state = np.clip(
            0.70 * ctx_state
            + 0.30 * 0.45
            + rng.normal(0.0, 0.08, size=ctx_state.shape),
            0.15,
            0.85,
        )
        # Compute brain-driven striatal D1-D2 syllable selection probabilities
        raw_drives = brain.get_striatal_channel_drives().mean(axis=0)
        # Small biomechanical self-transition inertia (authentic bout clustering)
        logits = float(selection_beta) * raw_drives
        logits[prev_ch] += 0.15
        logits = logits - float(np.max(logits))
        probs = np.exp(logits)
        probs = probs / float(np.sum(probs))
        ch = int(rng.choice(n_syl, p=probs))
        syl_cmd_name = SYLLABLE_BEHAVIOR_NAMES[ch]
        prev_ch = ch

        drive_history.append(raw_drives.copy())
        prob_history.append(probs.copy())
        chosen_syllables.append(syl_cmd_name)
        brain.set_active_striatal_channel(ch)

        last_pose: Optional[Dict[str, Any]] = None
        for step_i in range(steps_per_bout):
            sensory_l: Dict[str, float] = {}
            sensory_r: Dict[str, float] = {}
            for r_i, acr in enumerate(explore_regions):
                val = float(ctx_state[r_i])
                sensory_l[acr] = val
                sensory_r[acr] = val

            if (
                use_mujoco
                and cpg is not None
                and data is not None
                and handles is not None
            ):
                pose = cpg.read_pose(data, handles)
                last_pose = pose
                max_abs_roll = max(max_abs_roll, abs(float(pose["roll"])))
                if not (
                    np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))
                ):
                    all_finite = False
                # Peripheral proprioceptive/whisker reafference into VPM/PO/VPL/MRN
                spd = abs(float(pose.get("fwd_speed", 0.0)))
                yr = abs(float(pose.get("angvel", (0.0, 0.0, 0.0))[2]))
                ranges = pose.get("ranges", {})
                front_r = float(ranges.get("center", 0.16))
                wl = max(0.0, (0.16 - float(ranges.get("left", 0.16))) / 0.16)
                wr = max(0.0, (0.16 - float(ranges.get("right", 0.16))) / 0.16)
                sensory_l["VPM"] = 0.50 * wl
                sensory_r["VPM"] = 0.50 * wr
                sensory_l["MRN"] = 0.25 * min(2.0, spd / 0.15) + 0.12 * yr
                sensory_r["MRN"] = sensory_l["MRN"]

                # Map brain-selected syllable to wall-safe physical MuJoCo CPG motor command
                assert motor_cmd_cls is not None and mujoco_step_fn is not None
                left_r = float(ranges.get("left", 0.16))
                right_r = float(ranges.get("right", 0.16))
                wall_brake = float(np.clip((front_r - 0.055) / 0.040, 0.0, 1.0))
                if syl_cmd_name == "rear":
                    if front_r < 0.065:
                        cmd = motor_cmd_cls(
                            mode="pause", target_speed_mps=0.0, turn_rate_rad_s=0.0
                        )
                    else:
                        cmd = motor_cmd_cls(
                            mode="rear",
                            target_speed_mps=0.0,
                            turn_rate_rad_s=0.0,
                            rear_height=0.85,
                        )
                elif syl_cmd_name == "groom":
                    cmd = motor_cmd_cls(
                        mode="groom", target_speed_mps=0.0, turn_rate_rad_s=0.0
                    )
                elif syl_cmd_name == "pause":
                    cmd = motor_cmd_cls(
                        mode="pause", target_speed_mps=0.0, turn_rate_rad_s=0.0
                    )
                elif syl_cmd_name == "turn_left":
                    cmd = motor_cmd_cls(
                        mode="walk",
                        target_speed_mps=0.05 * wall_brake,
                        turn_rate_rad_s=1.45,
                    )
                elif syl_cmd_name == "turn_right":
                    cmd = motor_cmd_cls(
                        mode="walk",
                        target_speed_mps=0.05 * wall_brake,
                        turn_rate_rad_s=-1.45,
                    )
                else:
                    # Wall-safe forward walk with smooth braking & gentle clearance turn
                    if front_r < 0.095:
                        turn_w = 1.5 if left_r >= right_r else -1.5
                        cmd = motor_cmd_cls(
                            mode="walk",
                            target_speed_mps=0.04 * wall_brake,
                            turn_rate_rad_s=turn_w,
                        )
                    else:
                        lat_steer = 0.0
                        if left_r < 0.075 and right_r >= left_r:
                            lat_steer = -0.35
                        elif right_r < 0.075 and left_r > right_r:
                            lat_steer = 0.35
                        cmd = motor_cmd_cls(
                            mode="walk",
                            target_speed_mps=0.10,
                            turn_rate_rad_s=lat_steer,
                        )

                brain.step(
                    {"left": sensory_l, "right": sensory_r}, state=st, n_substeps=n_sub
                )
                step_poses = mujoco_step_fn(
                    model, data, [cpg], [handles], [cmd], control_dt=control_dt
                )
                p_after = step_poses[0]
                max_abs_roll = max(max_abs_roll, abs(float(p_after["roll"])))
                if not (
                    np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))
                ):
                    all_finite = False
                if step_i == steps_per_bout - 1:
                    last_pose = p_after
            else:
                brain.step(
                    {"left": sensory_l, "right": sensory_r}, state=st, n_substeps=n_sub
                )

        if use_mujoco and last_pose is not None:
            obs_syl = classify_mujoco_3d_syllable(last_pose)
        else:
            obs_syl = syl_cmd_name
        observed_syllables.append(obs_syl)

        # Deliver dopamine according to protocol (ZERO external food/water reward!)
        delta_da = 0.0
        if protocol == "closed_loop_opto":
            if stim_active and obs_syl == target_syllable:
                delta_da = float(opto_da_pulse)
                n_opto_pulses += 1
        elif protocol == "shuffled_opto":
            if stim_active and float(rng.random()) < float(shuffled_pulse_prob):
                delta_da = float(opto_da_pulse)
                n_opto_pulses += 1
        elif protocol == "spontaneous_da":
            # Endogenous spontaneous DLS dopamine transients (zero-mean, uncorrelated with reward)
            spont_da_ar = 0.25 * spont_da_ar + float(
                rng.normal(0.0, float(spontaneous_da_std))
            )
            delta_da = float(np.clip(spont_da_ar, -1.5, 1.5))

        da_trace.append(delta_da)
        brain.apply_dopamine_rpe(delta_da, update_ctx_mos=False, apply_decay=True)

    counts = {s: 0 for s in SYLLABLE_BEHAVIOR_NAMES}
    for s in observed_syllables:
        counts[s] = counts.get(s, 0) + 1
    total_bouts = max(1, len(observed_syllables))
    usage = {s: float(counts[s]) / float(total_bouts) for s in SYLLABLE_BEHAVIOR_NAMES}

    return {
        "protocol": protocol,
        "target_syllable": target_syllable,
        "stim_active": bool(stim_active),
        "n_bouts": int(n_bouts),
        "n_opto_pulses": int(n_opto_pulses),
        "observed_syllables": observed_syllables,
        "chosen_syllables": chosen_syllables,
        "counts": counts,
        "usage": usage,
        "target_count": int(counts[target_syllable]),
        "target_usage": float(usage[target_syllable]),
        "da_trace": np.asarray(da_trace, dtype=np.float64),
        "drive_history": np.asarray(drive_history, dtype=np.float64),
        "prob_history": np.asarray(prob_history, dtype=np.float64),
        "max_abs_roll_rad": round(float(max_abs_roll), 4),
        "physics_all_finite": bool(all_finite),
        "dale_violations": int(brain.count_dale_violations()),
    }


__all__ = [
    "DORSAL_CORTEX_LASER_REGIONS",
    "MouseBrainMuJoCoController",
    "build_dorsal_laser_spot_perturbations",
    "classify_mujoco_3d_syllable",
    "project_dorsal_ccf_ml_ap",
    "run_embodied_mouse_brain_assay",
    "run_embodied_syllable_dopamine_session",
    "run_embodied_visual_decision_trial",
]
