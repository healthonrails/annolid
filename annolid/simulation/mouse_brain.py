"""Whole-Brain Mouse Connectome Dynamics & Embodied MuJoCo Digital Twin Engine.

Built directly on published open-source mouse neuroscience datasets:
- Allen Mouse Brain Mesoscale Connectome (Oh et al., 2014, *Nature* 508:207-214)
- Allen Cortical-Thalamic Anatomical Hierarchy (Harris et al., 2019, *Nature* 575:195-202)
- Allen CCFv3 3D coordinates and Steinmetz et al. (2019, *Nature* 576:266-273) 38-area
  strictly disjoint parcellation (``core_38``) plus the complete 213-region mouse brain
  connectome (``whole_213``).

Design & Engineering Invariants
-------------------------------
1. **Lean-install & frozen-bundle safe:** Uses only Python stdlib + NumPy at import time;
   ``mujoco`` is imported lazily inside embodiment helpers. Asset discovery supports
   PyInstaller frozen bundles (``sys._MEIPASS``), ``importlib.resources``, and source trees.
2. **Strict local & long-range Dale's law (0 violations):** Both the analytical 2n x 2n
   Jacobian (``build_ei_jacobian``), the nonlinear RK2 rate-EI simulator (``rate_ei``),
   and the bilateral spiking LIF network (``spiking_lif``) enforce presynaptic polarity
   for every excitatory/inhibitory population and audit compliance programmatically via
   ``count_dale_violations()``.
3. **Exact Theory-Simulator Unification:** ``build_ei_jacobian`` is the exact analytical
   linearization of ``MouseWholeBrainSimulator._substep_rate_ei`` at its resting fixed
   point, driven by one shared ``MouseBrainBiophysicsConfig`` dataclass.
4. **Honest biomechanical framing:** Closed-loop embodiment interfaces with Annolid's
   ``MouseSpinalCPGController``, a hybrid 26-DOF kinematic-CPG + root-wrench biomechanical
   surrogate; motor commands are decoded strictly from brainstem/M1 output nuclei
   (``SCm``, ``MOp``, ``MRN``) with peripheral-only sensory entry (``LGd``/``SCs`` vision;
   ``VPM``/``VPL``/``PO``/``MRN`` somatomotor).
"""

from __future__ import annotations

from annolid.simulation.mouse_brain_connectome import (
    CORTICAL_DIVISIONS as CORTICAL_DIVISIONS,
    DEFAULT_BIOPHYSICS,
    DEFAULT_CONNECTOME_FILENAME as DEFAULT_CONNECTOME_FILENAME,
    MOTOR_BROADCAST_SOURCES as MOTOR_BROADCAST_SOURCES,
    MOUSE_CONNECTOME_METADATA,
    MOUSE_PATHWAY_GROUPS,
    SENSORY_PERIPHERAL_SOMATO as SENSORY_PERIPHERAL_SOMATO,
    SENSORY_PERIPHERAL_VISUAL as SENSORY_PERIPHERAL_VISUAL,
    SENSORY_RECEPTOR_TARGETS as SENSORY_RECEPTOR_TARGETS,
    SUPPORTED_HEMISPHERES,
    SUPPORTED_MOUSE_BRAIN_DYNAMICS,
    SUPPORTED_MOUSE_BRAIN_SCALES,
    SUPPORTED_NULL_MODELS,
    SUPPORTED_PERTURBATION_MODES,
    SYLLABLE_BEHAVIOR_NAMES,
    DaleStriatalPlasticityConfig,
    MouseBrainBiophysicsConfig,
    MouseBrainRegion,
    MouseBrainState,
    MouseConnectome,
    OptogeneticPerturbation,
    SparseSynapticWeights,
    _average_ranks_numpy as _average_ranks_numpy,
    _freeze_array as _freeze_array,
    _maslov_sneppen_directed_rewire as _maslov_sneppen_directed_rewire,
    _peak_transient_amp_fine as _peak_transient_amp_fine,
    _pure_numpy_expm_pade as _pure_numpy_expm_pade,
    _solve_continuous_lyapunov_numpy as _solve_continuous_lyapunov_numpy,
    _spearman_corr_numpy as _spearman_corr_numpy,
    _symmetric_degree_normalize as _symmetric_degree_normalize,
    audit_ei_jacobian_dale_violations,
    build_canonical_mouse_connectome,
    compute_connectome_spectral_diagnostics,
    default_mouse_connectome_asset_path,
)
from annolid.simulation.mouse_brain_embodied import (
    DORSAL_CORTEX_LASER_REGIONS,
    MouseBrainMuJoCoController,
    _shift_corrected_cv_r2 as _shift_corrected_cv_r2,
    build_dorsal_laser_spot_perturbations,
    classify_mujoco_3d_syllable,
    project_dorsal_ccf_ml_ap,
    run_embodied_mouse_brain_assay,
    run_embodied_syllable_dopamine_session,
    run_embodied_visual_decision_trial,
)
from annolid.simulation.mouse_brain_simulator import MouseWholeBrainSimulator

__all__ = [
    "DEFAULT_BIOPHYSICS",
    "DORSAL_CORTEX_LASER_REGIONS",
    "MOUSE_CONNECTOME_METADATA",
    "MOUSE_PATHWAY_GROUPS",
    "SUPPORTED_HEMISPHERES",
    "SUPPORTED_MOUSE_BRAIN_DYNAMICS",
    "SUPPORTED_MOUSE_BRAIN_SCALES",
    "SUPPORTED_NULL_MODELS",
    "SUPPORTED_PERTURBATION_MODES",
    "SYLLABLE_BEHAVIOR_NAMES",
    "DaleStriatalPlasticityConfig",
    "MouseBrainBiophysicsConfig",
    "MouseBrainMuJoCoController",
    "MouseBrainRegion",
    "MouseBrainState",
    "MouseConnectome",
    "MouseWholeBrainSimulator",
    "OptogeneticPerturbation",
    "SparseSynapticWeights",
    "audit_ei_jacobian_dale_violations",
    "build_canonical_mouse_connectome",
    "build_dorsal_laser_spot_perturbations",
    "classify_mujoco_3d_syllable",
    "compute_connectome_spectral_diagnostics",
    "default_mouse_connectome_asset_path",
    "project_dorsal_ccf_ml_ap",
    "run_embodied_mouse_brain_assay",
    "run_embodied_syllable_dopamine_session",
    "run_embodied_visual_decision_trial",
]
