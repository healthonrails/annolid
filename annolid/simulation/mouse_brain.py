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

from dataclasses import dataclass, field
from importlib import resources as importlib_resources
import json
import math
from pathlib import Path
import sys
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import numpy as np

if TYPE_CHECKING:
    from annolid.simulation.mouse_mujoco import MouseMotorCommand


DEFAULT_CONNECTOME_FILENAME = "allen_mouse_connectome_v1.json"

SUPPORTED_MOUSE_BRAIN_SCALES: Tuple[str, ...] = ("core_38", "whole_213")
SUPPORTED_MOUSE_BRAIN_DYNAMICS: Tuple[str, ...] = ("rate_ei", "spiking_lif")
SUPPORTED_NULL_MODELS: Tuple[str, ...] = (
    "intact",
    "unsigned",
    "symmetric",
    "symmetric_dale",
    "rewired",
    "rewired_unsigned",
    "distance",
    "distance_unsigned",
    "sign_shuffled",
)
MOUSE_CONNECTOME_METADATA: Dict[str, Any] = {
    "connectome_citation": "Oh et al. (2014) Nature 508, 207-214",
    "connectome_doi": "10.1038/nature13186",
    "hierarchy_citation": "Harris et al. (2019) Nature 575, 195-202",
    "hierarchy_doi": "10.1038/s41586-019-1716-z",
    "recordings_citation": "Steinmetz et al. (2019) Nature 576, 266-273",
    "recordings_doi": "10.1038/s41586-019-1787-x",
    "scales": SUPPORTED_MOUSE_BRAIN_SCALES,
    "asset_filename": DEFAULT_CONNECTOME_FILENAME,
}

SUPPORTED_PERTURBATION_MODES = frozenset(
    {
        "silence",
        "activate",
        "pv_activate",
        "pv_silence",
        "sever_outgoing",
        "sever_incoming",
        "sever_edge",
    }
)
SUPPORTED_HEMISPHERES = frozenset({"left", "right", "bilateral"})

# Canonical pathway groups over core_38 Steinmetz-mapped Oh-2014 regions
MOUSE_PATHWAY_GROUPS: Dict[str, Tuple[str, ...]] = {
    "visual_peripheral": ("LGd", "SCs"),
    "visual_cortex": ("VISp", "VISl", "VISpm", "VISam", "VISa"),
    "somatosensory_peripheral": ("VPM", "VPL", "PO"),
    "somatosensory_cortex": ("SSp",),
    "motor_cortex": ("MOp", "MOs"),
    "prefrontal_association": ("ACA", "PL", "ILA", "ORB", "RSP"),
    "basal_ganglia": ("CP", "ACB", "GPe", "SNr"),
    "midbrain_motor": ("SCm", "MRN", "PAG", "MB"),
    "thalamus": ("TH", "MD", "LD", "LP", "POL"),
    "hippocampal": ("CA1", "CA3", "DG", "SUB", "POST", "LS"),
    "olfactory": ("TT",),
}

CORTICAL_DIVISIONS = frozenset({"Isocortex", "OLF", "HPF", "CTXsp"})
MOTOR_BROADCAST_SOURCES = frozenset({"MOs", "MOp", "SCm"})
SENSORY_PERIPHERAL_VISUAL = frozenset({"LGd", "SCs"})
SENSORY_PERIPHERAL_SOMATO = frozenset({"VPM", "VPL", "PO", "MRN"})
SENSORY_RECEPTOR_TARGETS = frozenset(
    {
        "VISp",
        "VISl",
        "VISpm",
        "VISam",
        "VISa",
        "SSp",
        "LGd",
        "LP",
        "VPM",
        "VPL",
        "PO",
        "SCs",
    }
)


def default_mouse_connectome_asset_path() -> Path:
    """Resolve bundled Allen Mouse Connectome JSON across source, wheel, and frozen builds."""
    candidates: List[Path] = []
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        candidates.append(
            Path(getattr(sys, "_MEIPASS"))
            / "annolid"
            / "simulation"
            / "assets"
            / "mouse_brain"
            / DEFAULT_CONNECTOME_FILENAME
        )
    try:
        res = importlib_resources.files("annolid.simulation").joinpath(
            "assets", "mouse_brain", DEFAULT_CONNECTOME_FILENAME
        )
        res_path = Path(str(res))
        if res_path not in candidates:
            candidates.append(res_path)
    except (ModuleNotFoundError, FileNotFoundError, TypeError, OSError):
        pass
    src_path = (
        Path(__file__).resolve().parent
        / "assets"
        / "mouse_brain"
        / DEFAULT_CONNECTOME_FILENAME
    )
    if src_path not in candidates:
        candidates.append(src_path)

    for cand in candidates:
        if cand.is_file():
            return cand
    searched = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"Bundled Allen Mouse Connectome asset {DEFAULT_CONNECTOME_FILENAME!r} not found. "
        f"Searched: {searched}"
    )


def _freeze_array(arr: np.ndarray) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float64).copy()
    out.flags.writeable = False
    return out


@dataclass(frozen=True)
class MouseBrainRegion:
    """Metadata for a single anatomical region in the Allen Mouse Brain Atlas."""

    index: int
    acronym: str
    name: str
    division: str
    neurotransmitter: str
    dale_sign: float
    hierarchy_score: Optional[float] = None
    ccf_centroid_mm: Optional[Tuple[float, float, float]] = None
    mixed_or_modulatory: Optional[str] = None


@dataclass(frozen=True)
class MouseBrainState:
    """Two-axis physiological neuromodulatory state vector."""

    engagement: float = (
        1.0  # Axis 1: task engagement / cholinergic balanced conductance [0, 1]
    )
    arousal: float = 0.55  # Axis 2: noradrenergic pupil-linked arousal [0, 1]
    dopamine: float = (
        0.0  # Reward prediction error / striatal plasticity modulation [-1, 1]
    )

    def __post_init__(self) -> None:
        for fname in ("engagement", "arousal", "dopamine"):
            val = float(getattr(self, fname))
            if not math.isfinite(val):
                raise ValueError(f"MouseBrainState.{fname} must be finite, got {val!r}")
        if not (0.0 <= float(self.engagement) <= 1.0):
            raise ValueError(
                f"MouseBrainState.engagement must be in [0, 1], got {self.engagement}"
            )
        if not (0.0 <= float(self.arousal) <= 1.0):
            raise ValueError(
                f"MouseBrainState.arousal must be in [0, 1], got {self.arousal}"
            )
        if not (-1.0 <= float(self.dopamine) <= 1.0):
            raise ValueError(
                f"MouseBrainState.dopamine must be in [-1, 1], got {self.dopamine}"
            )

    @classmethod
    def passive(cls) -> "MouseBrainState":
        """Canonical passive / disengaged physiological state."""
        return cls(engagement=0.0, arousal=0.25, dopamine=0.0)

    @classmethod
    def active_engaged(cls) -> "MouseBrainState":
        """Canonical active task-engaged physiological state."""
        return cls(engagement=1.0, arousal=0.55, dopamine=0.0)

    @classmethod
    def active_high_arousal(cls) -> "MouseBrainState":
        """Canonical active task-engaged + high pupil arousal state."""
        return cls(engagement=1.0, arousal=0.95, dopamine=0.0)

    @classmethod
    def from_name(cls, name: Optional[str]) -> "MouseBrainState":
        """Resolve a named canonical brain state (defaults to ``active_engaged``)."""
        key = str(name or "active_engaged").strip().lower()
        if key in {"passive", "passive_disengaged", "disengaged"}:
            return cls.passive()
        if key in {"active_high_arousal", "high_arousal", "high_pupil"}:
            return cls.active_high_arousal()
        return cls.active_engaged()


@dataclass(frozen=True)
class MouseBrainBiophysicsConfig:
    """Shared unified biophysical parameters for BOTH exact Jacobian theory and rate_ei."""

    lam_base: float = 26.0
    lam_eng: float = 38.0
    lam_aro: float = 17.5
    w_loc_base: float = 75.0
    w_loc_eng: float = 185.0
    w_loc_aro: float = 65.0
    w_gaba_loc_base: float = 18.0
    w_gaba_loc_eng: float = 22.0
    w_gaba_loc_aro: float = 8.0
    k_gaba_local: float = 12.0
    g_long_base: float = 14.0
    g_long_eng: float = 18.0
    g_long_aro: float = 2.0
    g_gaba_base: float = 16.0
    g_gaba_eng: float = 20.0
    g_gaba_aro: float = 2.0
    g_contra_ratio: float = 0.22
    ff_inhib_base: float = 0.90
    ff_inhib_aro: float = 0.05
    gaba_to_i_ratio: float = 0.35
    k_ei_base: float = 1.24
    k_ei_ctx_disinhib: float = 0.07
    sigma_global_base: float = 0.44
    sigma_global_eng: float = 0.18
    sigma_global_aro: float = 0.24
    sigma_global_floor: float = 0.02
    rate_scale_r_max: float = 3.5

    def eval_state(self, state: MouseBrainState) -> Dict[str, float]:
        eng = float(state.engagement)
        aro = float(state.arousal)
        return {
            "lam": max(4.0, self.lam_base + self.lam_eng * eng - self.lam_aro * aro),
            "w_loc": max(
                0.0, self.w_loc_base + self.w_loc_eng * eng + self.w_loc_aro * aro
            ),
            "w_gaba_loc": max(
                2.0,
                self.w_gaba_loc_base
                + self.w_gaba_loc_eng * eng
                - self.w_gaba_loc_aro * aro,
            ),
            "k_gaba_local": float(self.k_gaba_local),
            "g_long": max(
                0.0, self.g_long_base + self.g_long_eng * eng + self.g_long_aro * aro
            ),
            "g_gaba": max(
                0.0, self.g_gaba_base + self.g_gaba_eng * eng + self.g_gaba_aro * aro
            ),
            "ff_r": min(0.99, max(0.0, self.ff_inhib_base + self.ff_inhib_aro * aro)),
            "gaba_to_i_ratio": float(self.gaba_to_i_ratio),
            "k_ei_base": float(self.k_ei_base),
            "k_ei_ctx_disinhib": float(self.k_ei_ctx_disinhib * eng),
            "sigma_global": max(
                self.sigma_global_floor,
                self.sigma_global_base
                - self.sigma_global_eng * eng
                - self.sigma_global_aro * aro,
            ),
        }


DEFAULT_BIOPHYSICS = MouseBrainBiophysicsConfig()

SYLLABLE_BEHAVIOR_NAMES: Tuple[str, ...] = (
    "walk",
    "turn_left",
    "turn_right",
    "rear",
    "groom",
    "pause",
)


@dataclass(frozen=True)
class DaleStriatalPlasticityConfig:
    """Opt-in Dale-compliant D1/D2 corticostriatal dopamine plasticity & motor gating.

    Implements three-factor dopamine RPE plasticity on existing Allen glutamatergic
    corticostriatal (``Ctx -> CP_D1 / CP_D2``) and visual-to-premotor (``Ctx -> MOs``)
    pathways together with the canonical basal ganglia direct (``CP_D1 -| SNr``) and
    indirect (``CP_D2 -| GPe -| SNr``) motor-gating loops.
    """

    enabled: bool = True
    n_channels: int = 1
    enforce_dale: bool = True
    enable_d2_indirect: bool = True
    eta_d1: float = 0.28
    eta_d2: float = 0.24
    eta_ctx_mos: float = 0.16
    w_decay: float = 0.006
    tau_elig_sec: float = 0.30
    tau_msn_sec: float = 0.025
    d1_snr_gain: float = 0.48
    d2_gpe_gain: float = 0.52
    gpe_snr_gain: float = 0.45
    snr_motor_gate_gain: float = 0.42
    passive_d2_brake: float = 0.95
    baseline_w_scale: float = 1.0
    max_plastic_weight: float = 1.25

    def __post_init__(self) -> None:
        if isinstance(self.n_channels, bool) or not isinstance(
            self.n_channels, (int, np.integer)
        ):
            raise ValueError(
                f"n_channels must be an integer >= 1, got {self.n_channels!r}"
            )
        if int(self.n_channels) < 1:
            raise ValueError(f"n_channels must be >= 1, got {self.n_channels}")
        for fname in (
            "eta_d1",
            "eta_d2",
            "eta_ctx_mos",
            "w_decay",
            "tau_elig_sec",
            "tau_msn_sec",
            "d1_snr_gain",
            "d2_gpe_gain",
            "gpe_snr_gain",
            "snr_motor_gate_gain",
            "passive_d2_brake",
            "baseline_w_scale",
            "max_plastic_weight",
        ):
            val = float(getattr(self, fname))
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(
                    f"DaleStriatalPlasticityConfig.{fname} must be finite and >= 0, got {val!r}"
                )
        if float(self.w_decay) > 1.0:
            raise ValueError(
                f"DaleStriatalPlasticityConfig.w_decay must be in [0, 1], got {self.w_decay!r}"
            )
        if float(self.tau_elig_sec) <= 0.0 or float(self.tau_msn_sec) <= 0.0:
            raise ValueError("tau_elig_sec and tau_msn_sec must be > 0")
        if float(self.max_plastic_weight) <= 0.0:
            raise ValueError("max_plastic_weight must be > 0")


@dataclass(frozen=True)
class OptogeneticPerturbation:
    """In-silico optogenetic or causal pathway-severing intervention."""

    region: str
    mode: str = "silence"
    hemisphere: str = "bilateral"
    strength: float = 1.0
    start_sec: float = 0.0
    end_sec: float = 1e9
    target_post_region: Optional[str] = None

    def __post_init__(self) -> None:
        if not self.region or not isinstance(self.region, str):
            raise ValueError(
                "OptogeneticPerturbation.region must be a non-empty string"
            )
        if self.mode not in SUPPORTED_PERTURBATION_MODES:
            raise ValueError(
                f"Unknown perturbation mode {self.mode!r}; expected one of "
                f"{sorted(SUPPORTED_PERTURBATION_MODES)}"
            )
        if self.hemisphere not in SUPPORTED_HEMISPHERES:
            raise ValueError(
                f"Unknown hemisphere {self.hemisphere!r}; expected one of "
                f"{sorted(SUPPORTED_HEMISPHERES)}"
            )
        for fname in ("strength", "start_sec", "end_sec"):
            val = float(getattr(self, fname))
            if not math.isfinite(val):
                raise ValueError(
                    f"OptogeneticPerturbation.{fname} must be finite, got {val!r}"
                )
        if float(self.strength) < 0.0:
            raise ValueError(
                f"OptogeneticPerturbation.strength must be >= 0, got {self.strength}"
            )
        if float(self.start_sec) > float(self.end_sec):
            raise ValueError(
                f"OptogeneticPerturbation start_sec ({self.start_sec}) > end_sec ({self.end_sec})"
            )
        if self.mode == "sever_edge" and not self.target_post_region:
            raise ValueError(
                "OptogeneticPerturbation mode='sever_edge' requires target_post_region"
            )

    def is_active_at(self, t_sec: float) -> bool:
        return self.start_sec <= t_sec <= self.end_sec


def _symmetric_degree_normalize(mat: np.ndarray) -> np.ndarray:
    """Symmetrize and apply D^{-1/2} S D^{-1/2} so output is EXACTLY symmetric & normal."""
    S = 0.5 * (mat + mat.T)
    np.fill_diagonal(S, 0.0)
    deg = S.sum(axis=1)
    inv_sqrt = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    out = S * inv_sqrt[:, None] * inv_sqrt[None, :]
    out = 0.5 * (out + out.T)
    np.fill_diagonal(out, 0.0)
    return out


def _maslov_sneppen_directed_rewire(
    mat: np.ndarray,
    *,
    rng: np.random.Generator,
    swaps_per_edge: int = 8,
    companion: Optional[np.ndarray] = None,
) -> np.ndarray | Tuple[np.ndarray, np.ndarray]:
    """Directed degree-preserving Maslov-Sneppen edge swapping on weighted matrix.

    Preserves exact binary in-degree and out-degree of every node, zero diagonal,
    and exact multiset of nonzero edge weights. When ``companion`` is provided
    (same shape & support as ``mat``), applies the exact same edge swaps to both
    matrices so edge-level correspondence is strictly preserved.
    """
    n = mat.shape[0]
    rows, cols = np.nonzero(mat)
    m = int(rows.size)
    if m < 4:
        if companion is not None:
            return mat.copy(), companion.copy()
        return mat.copy()
    edges: List[Tuple[int, int]] = [(int(r), int(c)) for r, c in zip(rows, cols)]
    weights = [float(mat[r, c]) for r, c in edges]
    comp_weights = (
        [float(companion[r, c]) for r, c in edges] if companion is not None else None
    )
    edge_set = set(edges)

    n_attempts = max(100, m * swaps_per_edge)
    for _ in range(n_attempts):
        i1 = int(rng.integers(0, m))
        i2 = int(rng.integers(0, m - 1))
        if i2 >= i1:
            i2 += 1
        u, v = edges[i1]
        x, y = edges[i2]
        if u == y or x == v or u == x or v == y:
            continue
        if (u, y) in edge_set or (x, v) in edge_set:
            continue
        edge_set.remove((u, v))
        edge_set.remove((x, y))
        edge_set.add((u, y))
        edge_set.add((x, v))
        edges[i1] = (u, y)
        edges[i2] = (x, v)

    out = np.zeros((n, n), dtype=np.float64)
    for (r, c), w in zip(edges, weights):
        out[r, c] = w
    np.fill_diagonal(out, 0.0)
    if comp_weights is not None:
        comp_out = np.zeros((n, n), dtype=np.float64)
        for (r, c), cw in zip(edges, comp_weights):
            comp_out[r, c] = cw
        np.fill_diagonal(comp_out, 0.0)
        return out, comp_out
    return out


@dataclass
class MouseConnectome:
    """Directed, Dale-signed Allen Mouse Brain mesoscale connectome.

    Dynamical matrices ``A_ipsi``, ``A_contra``, ``A_glu``, ``A_gaba`` use
    ``[post, pre]`` convention (``A[i, j]`` = projection from presynaptic ``j`` to
    postsynaptic ``i``). ``W_ipsi_raw`` / ``W_contra_raw`` preserve Oh et al. (2014)
    ``[source, target]`` convention. All arrays are read-only to prevent mutation bugs.
    """

    scale: str
    regions: Tuple[MouseBrainRegion, ...]
    W_ipsi_raw: np.ndarray
    W_contra_raw: np.ndarray
    A_ipsi: np.ndarray
    A_contra: np.ndarray
    A_glu: np.ndarray
    A_gaba: np.ndarray
    dale_signs: np.ndarray
    is_cortical: np.ndarray
    distance_mm: np.ndarray
    hierarchy: np.ndarray
    metadata: Dict[str, Any] = field(default_factory=dict)
    _region_index_cache: Dict[str, int] = field(
        default_factory=dict, init=False, repr=False
    )

    def __post_init__(self) -> None:
        self.W_ipsi_raw = _freeze_array(self.W_ipsi_raw)
        self.W_contra_raw = _freeze_array(self.W_contra_raw)
        self.A_ipsi = _freeze_array(self.A_ipsi)
        self.A_contra = _freeze_array(self.A_contra)
        self.A_glu = _freeze_array(self.A_glu)
        self.A_gaba = _freeze_array(self.A_gaba)
        self.dale_signs = _freeze_array(self.dale_signs)
        self.is_cortical = np.asarray(self.is_cortical, dtype=bool).copy()
        self.is_cortical.flags.writeable = False
        self.distance_mm = _freeze_array(self.distance_mm)
        self.hierarchy = _freeze_array(self.hierarchy)
        self._region_index_cache = {r.acronym: r.index for r in self.regions}

    @property
    def n_regions(self) -> int:
        return len(self.regions)

    @property
    def acronyms(self) -> Tuple[str, ...]:
        return tuple(r.acronym for r in self.regions)

    def region_index(self) -> Dict[str, int]:
        return dict(self._region_index_cache)

    def has_region(self, acronym: str) -> bool:
        return acronym in self._region_index_cache

    def index_of(self, acronym: str) -> int:
        if acronym not in self._region_index_cache:
            raise KeyError(
                f"Unknown region {acronym!r} in MouseConnectome(scale={self.scale!r})"
            )
        return self._region_index_cache[acronym]

    def signed_ipsi(self) -> np.ndarray:
        return self.A_glu - self.A_gaba

    def make_null(self, mode: str, *, seed: int = 42) -> "MouseConnectome":
        """Build a rigorously controlled structural or neurotransmitter null model.

        Modes:
        - ``"intact"``: original Dale-signed directed Oh (2014) connectome.
        - ``"unsigned"``: exact Oh (2014) directed weights, all signs set to ``+1``.
        - ``"symmetric"``: strictly symmetric normal ``D^{-1/2} S D^{-1/2}`` weights, all ``+1``.
        - ``"symmetric_dale"``: strictly symmetric topology with preserved Dale signs.
        - ``"rewired"``: exact Maslov-Sneppen directed in/out-degree-preserving rewiring
          with preserved Dale signs.
        - ``"rewired_unsigned"``: Maslov-Sneppen rewiring with all signs ``+1``.
        - ``"distance"``: exponential Euclidean distance wiring (requires nonzero ``distance_mm``),
          with preserved Dale signs (or ``"distance_unsigned"`` for all ``+1``).
        - ``"sign_shuffled"``: exact Oh (2014) topology with permuted GABA/GLU region identities.
        """
        if mode == "intact":
            return self
        rng = np.random.default_rng(int(seed))
        n = self.n_regions
        A_new = self.A_ipsi.copy()
        Ac_new = self.A_contra.copy()
        W_raw_new = self.W_ipsi_raw.copy()
        Wc_raw_new = self.W_contra_raw.copy()
        signs_new = self.dale_signs.copy()

        if mode == "unsigned":
            signs_new = np.ones(n, dtype=np.float64)
        elif mode in ("symmetric", "symmetric_dale"):
            A_new = _symmetric_degree_normalize(A_new)
            Ac_new = _symmetric_degree_normalize(Ac_new)
            W_raw_new = 0.5 * (W_raw_new + W_raw_new.T)
            Wc_raw_new = 0.5 * (Wc_raw_new + Wc_raw_new.T)
            np.fill_diagonal(W_raw_new, 0.0)
            np.fill_diagonal(Wc_raw_new, 0.0)
            if mode == "symmetric":
                signs_new = np.ones(n, dtype=np.float64)
        elif mode in ("rewired", "rewired_unsigned"):
            # Maslov-Sneppen preserves exact in-degree & out-degree of every region
            # and rewires W_raw [source, target] in lockstep with A.T [source, target]
            # so edge correspondence (W_raw[j, i] > 0 <-> A[i, j] > 0) stays exact.
            W_raw_new, A_T_new = _maslov_sneppen_directed_rewire(
                W_raw_new, rng=rng, companion=A_new.T
            )
            A_new = A_T_new.T
            A_new = A_new / np.maximum(A_new.sum(axis=1, keepdims=True), 1e-8)
            Wc_raw_new, Ac_T_new = _maslov_sneppen_directed_rewire(
                Wc_raw_new, rng=rng, companion=Ac_new.T
            )
            Ac_new = Ac_T_new.T
            Ac_new = Ac_new / np.maximum(Ac_new.sum(axis=1, keepdims=True), 1e-8)
            if mode == "rewired_unsigned":
                signs_new = np.ones(n, dtype=np.float64)
        elif mode in ("distance", "distance_unsigned"):
            pos_d = self.distance_mm[self.distance_mm > 0.0]
            if pos_d.size == 0:
                raise ValueError(
                    f"Distance null requires nonzero pairwise distances; "
                    f"MouseConnectome(scale={self.scale!r}) has no 3D CCF centroids."
                )
            lam_d = float(np.median(pos_d)) * 0.55
            D_w = np.exp(-self.distance_mm / max(lam_d, 1e-6))
            np.fill_diagonal(D_w, 0.0)
            # Match exact binary sparsity of intact A_ipsi so density is controlled
            nnz_target = int(np.sum(self.A_ipsi > 0))
            flat_idx = np.argsort(-D_w.ravel())[:nnz_target]
            mask_d = np.zeros(n * n, dtype=bool)
            mask_d[flat_idx] = True
            D_sparse = np.where(mask_d.reshape(n, n), D_w, 0.0)
            np.fill_diagonal(D_sparse, 0.0)
            A_new = D_sparse / np.maximum(D_sparse.sum(axis=1, keepdims=True), 1e-8)
            Ac_new = A_new.copy()
            W_raw_new = D_sparse.T.copy()
            Wc_raw_new = D_sparse.T.copy()
            if mode == "distance_unsigned":
                signs_new = np.ones(n, dtype=np.float64)
        elif mode == "sign_shuffled":
            signs_new = rng.permutation(signs_new)
        else:
            raise ValueError(
                f"Unknown null mode {mode!r}; expected one of intact, unsigned, "
                "symmetric, symmetric_dale, rewired, rewired_unsigned, "
                "distance, distance_unsigned, sign_shuffled"
            )

        A_glu_new = np.where(signs_new[None, :] > 0.0, A_new, 0.0)
        A_gaba_new = np.where(signs_new[None, :] < 0.0, A_new, 0.0)
        new_regions = tuple(
            MouseBrainRegion(
                index=r.index,
                acronym=r.acronym,
                name=r.name,
                division=r.division,
                neurotransmitter="glutamate" if signs_new[r.index] > 0 else "gaba",
                dale_sign=float(signs_new[r.index]),
                hierarchy_score=r.hierarchy_score,
                ccf_centroid_mm=r.ccf_centroid_mm,
                mixed_or_modulatory=r.mixed_or_modulatory,
            )
            for r in self.regions
        )
        return MouseConnectome(
            scale=f"{self.scale}:{mode}",
            regions=new_regions,
            W_ipsi_raw=W_raw_new,
            W_contra_raw=Wc_raw_new,
            A_ipsi=A_new,
            A_contra=Ac_new,
            A_glu=A_glu_new,
            A_gaba=A_gaba_new,
            dale_signs=signs_new,
            is_cortical=self.is_cortical,
            distance_mm=self.distance_mm,
            hierarchy=self.hierarchy,
            metadata={**self.metadata, "null_mode": mode, "null_seed": int(seed)},
        )

    def build_ei_jacobian(
        self,
        state: MouseBrainState,
        *,
        use_local_ei: bool = True,
        config: MouseBrainBiophysicsConfig = DEFAULT_BIOPHYSICS,
    ) -> np.ndarray:
        """Construct the exact linear dynamical Jacobian ``J`` (units: ``s^-1``).

        When ``use_local_ei=True``, returns the strictly Dale-compliant ``(2n x 2n)``
        balanced E/I Jacobian that is the EXACT fixed-point linearization of
        ``MouseWholeBrainSimulator._substep_rate_ei``:
        - Glutamatergic regions (``dale_sign > 0``): excitatory local recurrence ``+w_loc``,
          excitatory local ``E -> PV`` (``+w_loc``), long-range ``+g_long * A_glu`` to E,
          and disynaptic feedforward ``+ff_r * g_long * A_glu`` to distant PV.
        - GABAergic nuclei (``dale_sign < 0``): inhibitory local collaterals ``-w_gaba_loc``
          (ZERO local excitation), long-range ``-g_gaba * A_gaba`` to distant E, and
          ``-gaba_to_i_ratio * g_gaba * A_gaba`` to distant PV.
        - Local PV interneurons (columns ``n..2n-1``): strictly diagonal local inhibition
          (ZERO off-diagonal projections to distant areas).

        When ``use_local_ei=False``, returns the single-population ``(n x n)`` Jacobian
        used for Proposition 1 normal/symmetric verification.
        """
        n = self.n_regions
        p = config.eval_state(state)
        lam = p["lam"]
        g_long = p["g_long"]

        if not use_local_ei:
            # Single-population operator (symmetric/normal when connectome is symmetric)
            g_single = min(lam * 0.85, g_long)
            return -lam * np.eye(n, dtype=np.float64) + g_single * self.A_ipsi

        w_loc = p["w_loc"]
        w_gaba_loc = p["w_gaba_loc"]
        k_gaba = p["k_gaba_local"]
        g_gaba = p["g_gaba"]
        ff_r = p["ff_r"]
        k_vec = np.where(
            self.is_cortical,
            p["k_ei_base"] - p["k_ei_ctx_disinhib"],
            p["k_ei_base"],
        )
        d_glu = (self.dale_signs > 0.0).astype(np.float64)
        d_gaba = (self.dale_signs < 0.0).astype(np.float64)

        J_ee = (
            np.diag(-lam + w_loc * d_glu - w_gaba_loc * d_gaba)
            + g_long * self.A_glu
            - g_gaba * self.A_gaba
        )
        # Local PV interneurons ONLY inhibit local projection neurons (0 off-diagonal!)
        J_ei = -np.diag(k_vec * w_loc * d_glu + k_gaba * d_gaba)
        J_ie = (
            np.diag(w_loc * d_glu)
            + (ff_r * g_long) * self.A_glu
            - (p["gaba_to_i_ratio"] * g_gaba) * self.A_gaba
        )
        J_ii = np.diag(-lam - k_vec * w_loc * d_glu - k_gaba * d_gaba)
        return np.block([[J_ee, J_ei], [J_ie, J_ii]])


def audit_ei_jacobian_dale_violations(
    J: np.ndarray,
    dale_signs: np.ndarray,
    *,
    reference_dale_signs: Optional[np.ndarray] = None,
    tol: float = 1e-12,
) -> int:
    """Count strict local + long-range Dale's-law violations on a ``(2n x 2n)`` E/I Jacobian."""
    n = int(dale_signs.shape[0])
    if J.shape != (2 * n, 2 * n):
        raise ValueError(f"Expected ({2 * n}, {2 * n}) E/I Jacobian, got {J.shape}")
    expected_signs = (
        np.asarray(reference_dale_signs, dtype=np.float64)
        if reference_dale_signs is not None
        else np.asarray(dale_signs, dtype=np.float64)
    )
    viol = 0
    for j in range(n):
        col = J[:, j].copy()
        col[j] = 0.0  # diagonal carries membrane leak
        if expected_signs[j] > 0.0:
            viol += int(np.sum(col < -tol))
        else:
            viol += int(np.sum(col > tol))
            # GABAergic nucleus cannot have positive net self-excitation (> 0)
            if J[j, j] > tol:
                viol += 1
    for j in range(n):
        col = J[:, n + j].copy()
        # Local PV interneuron cannot have net positive self-excitation (> 0)
        if J[n + j, n + j] > tol:
            viol += 1
        col[n + j] = 0.0  # diagonal carries membrane leak + PV->PV
        viol += int(np.sum(col > tol))
        # Local PV interneurons must not project long-range
        off_e = np.delete(J[:n, n + j], j)
        off_i = np.delete(J[n:, n + j], j)
        viol += int(np.sum(np.abs(off_e) > tol) + np.sum(np.abs(off_i) > tol))
    return viol


def _pure_numpy_expm_pade(A: np.ndarray) -> np.ndarray:
    """Pure-NumPy [6/6] Padé matrix exponential with trace shift & scaling-and-squaring."""
    M = np.asarray(A, dtype=np.float64)
    if M.ndim != 2 or M.shape[0] != M.shape[1]:
        raise ValueError(f"expm requires a square 2D matrix, got shape {M.shape}")
    if not np.all(np.isfinite(M)):
        raise ValueError("expm input contains NaN or Inf")
    n = M.shape[0]
    if n == 0:
        return np.zeros((0, 0), dtype=np.float64)
    # Trace shift improves conditioning & cuts squarings for stiff negative-trace Jacobians
    mu = float(np.trace(M)) / n
    Ms = M - mu * np.eye(n, dtype=np.float64)
    norm1 = float(np.linalg.norm(Ms, ord=1))
    s = max(0, int(math.ceil(math.log2(max(norm1 / 0.25, 1.0)))))
    A_s = Ms / (2.0**s)
    eye = np.eye(n, dtype=np.float64)
    A2 = A_s @ A_s
    A4 = A2 @ A2
    A6 = A4 @ A2
    c = (1.0, 0.5, 5.0 / 44.0, 1.0 / 66.0, 1.0 / 792.0, 1.0 / 15840.0, 1.0 / 665280.0)
    U = A_s @ (c[1] * eye + c[3] * A2 + c[5] * A4)
    V = c[0] * eye + c[2] * A2 + c[4] * A4 + c[6] * A6
    X = np.linalg.solve(V - U, V + U)
    # Fold trace shift into X before squaring to prevent extreme-trace 0*inf NaN
    mu_step = mu / (2.0**s)
    if -700.0 <= mu_step <= 700.0:
        X = float(math.exp(mu_step)) * X
        for _ in range(s):
            X = X @ X
        return X
    for _ in range(s):
        X = X @ X
    if mu < -700.0:
        return np.zeros_like(X)
    return float(math.exp(min(mu, 700.0))) * X


def _solve_continuous_lyapunov_numpy(
    J: np.ndarray,
    Q: np.ndarray,
    *,
    tol: float = 1e-11,
    max_iter: int = 32,
    residual_tol: float = 1e-6,
) -> np.ndarray:
    """Solve ``J C + C J^T + Q = 0`` for Hurwitz ``J`` via Cayley-Smith squared-doubling."""
    J_a = np.asarray(J, dtype=np.float64)
    Q_a = np.asarray(Q, dtype=np.float64)
    if J_a.ndim != 2 or J_a.shape[0] != J_a.shape[1] or Q_a.shape != J_a.shape:
        raise ValueError(
            f"Lyapunov solver requires matching square 2D matrices, got J={J_a.shape}, Q={Q_a.shape}"
        )
    if not (np.all(np.isfinite(J_a)) and np.all(np.isfinite(Q_a))):
        raise ValueError("Lyapunov solver inputs contain NaN or Inf")

    eigs = np.linalg.eigvals(J_a)
    absc = float(np.max(np.real(eigs)))
    if absc >= -1e-9:
        raise ValueError(
            f"Continuous Lyapunov equation requires Hurwitz-stable J (abscissa={absc:.4e} >= 0)"
        )

    n = J_a.shape[0]
    eye = np.eye(n, dtype=np.float64)
    inf_norm = max(float(np.linalg.norm(J_a, ord=np.inf)), 1.0)
    # Geometric-mean Cayley shift balances slow & stiff eigenmodes
    p = math.sqrt(max(abs(absc), 1e-3) * inf_norm)
    J_minus = J_a - p * eye
    A_d = np.linalg.solve(J_minus, J_a + p * eye)
    tmp = np.linalg.solve(J_minus, Q_a)
    X = 2.0 * p * np.linalg.solve(J_minus, tmp.T).T
    X = 0.5 * (X + X.T)

    Ak = A_d
    converged = False
    for _ in range(max_iter):
        X_next = X + Ak @ X @ Ak.T
        diff = float(np.linalg.norm(X_next - X, ord="fro"))
        denom = max(float(np.linalg.norm(X_next, ord="fro")), 1e-12)
        X = 0.5 * (X_next + X_next.T)
        if not np.all(np.isfinite(X)):
            raise RuntimeError(
                "Cayley-Smith Lyapunov doubling diverged to non-finite values"
            )
        if diff / denom < tol:
            converged = True
            break
        Ak = Ak @ Ak

    res_num = float(np.linalg.norm(J_a @ X + X @ J_a.T + Q_a, ord="fro"))
    j_norm = float(np.linalg.norm(J_a, ord="fro"))
    x_norm = float(np.linalg.norm(X, ord="fro"))
    q_norm = float(np.linalg.norm(Q_a, ord="fro"))
    res_den = max(2.0 * j_norm * x_norm + q_norm, 1.0)
    rel_res = res_num / res_den
    if not converged or rel_res > residual_tol:
        raise RuntimeError(
            f"Cayley-Smith Lyapunov solver failed to converge "
            f"(converged={converged}, rel_residual={rel_res:.3e})"
        )
    return X


def _average_ranks_numpy(x: np.ndarray) -> np.ndarray:
    """Pure-NumPy midrank (average-tie) ranking matching scipy.stats.rankdata."""
    arr = np.asarray(x, dtype=np.float64).ravel()
    n = arr.size
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    sorted_vals = arr[order]
    # Locate boundaries of tied runs
    diff = np.empty(n, dtype=bool)
    diff[0] = True
    if n > 1:
        diff[1:] = sorted_vals[1:] != sorted_vals[:-1]
    starts = np.flatnonzero(diff)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = n
    midranks = 0.5 * (starts + ends - 1)
    sorted_ranks = np.repeat(midranks, ends - starts)
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = sorted_ranks
    return ranks


def _spearman_corr_numpy(a: np.ndarray, b: np.ndarray) -> float:
    """Exact pure-NumPy tie-aware Spearman rank correlation matching scipy.stats.spearmanr."""
    xa = np.asarray(a, dtype=np.float64).ravel()
    xb = np.asarray(b, dtype=np.float64).ravel()
    if xa.size != xb.size:
        raise ValueError(
            f"Spearman inputs must have equal length: {xa.size} vs {xb.size}"
        )
    if xa.size < 3:
        return 0.0
    if not (np.all(np.isfinite(xa)) and np.all(np.isfinite(xb))):
        raise ValueError("Spearman inputs contain NaN or Inf")
    ra = _average_ranks_numpy(xa)
    rb = _average_ranks_numpy(xb)
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    denom = float(np.sqrt(np.sum(ra * ra) * np.sum(rb * rb)))
    return float(np.sum(ra * rb) / denom) if denom > 1e-12 else 0.0


def _peak_transient_amp_fine(
    J: np.ndarray,
    n_ee: int,
    *,
    t_max_sec: float = 0.25,
    n_grid: int = 101,
) -> Tuple[float, float, float]:
    """Compute fine-grid + golden-section refined peak transient gain over [0, t_max_sec].

    Returns ``(peak_all, peak_ee, t_peak_ee_ms)``.
    """
    ts = np.linspace(0.0, t_max_sec, n_grid)
    peak_all = 1.0
    peak_ee = 1.0
    best_idx = 0
    best_all_idx = 0
    for idx, t in enumerate(ts):
        if t <= 0.0:
            continue
        E = _pure_numpy_expm_pade(J * float(t))
        n_all = float(np.linalg.norm(E, ord=2))
        n_e = float(np.linalg.norm(E[:n_ee, :n_ee], ord=2))
        if n_all > peak_all:
            peak_all = n_all
            best_all_idx = idx
        if n_e > peak_ee:
            peak_ee = n_e
            best_idx = idx

    def _golden_refine(
        b_idx: int, cur_val: float, subblock: bool
    ) -> Tuple[float, float]:
        t_best = float(ts[b_idx])
        if not (0 < b_idx < n_grid - 1):
            return cur_val, t_best
        lo = float(ts[b_idx - 1])
        hi = float(ts[b_idx + 1])
        phi = 0.5 * (math.sqrt(5.0) - 1.0)
        c = hi - phi * (hi - lo)
        d = lo + phi * (hi - lo)

        def _eval(tv: float) -> float:
            em = _pure_numpy_expm_pade(J * tv)
            return float(np.linalg.norm(em[:n_ee, :n_ee] if subblock else em, ord=2))

        fc = _eval(c)
        fd = _eval(d)
        for _ in range(10):
            if fc > fd:
                hi, d, fd = d, c, fc
                c = hi - phi * (hi - lo)
                fc = _eval(c)
            else:
                lo, c, fc = c, d, fd
                d = lo + phi * (hi - lo)
                fd = _eval(d)
        if fc >= fd and fc > cur_val:
            return fc, c
        if fd > cur_val:
            return fd, d
        return cur_val, t_best

    peak_ee, t_peak_sec = _golden_refine(best_idx, peak_ee, True)
    peak_all, _ = _golden_refine(best_all_idx, peak_all, False)
    return peak_all, peak_ee, t_peak_sec * 1000.0


def compute_connectome_spectral_diagnostics(
    connectome: MouseConnectome,
    state: MouseBrainState,
    *,
    use_local_ei: bool = True,
    fixed_noise_q: bool = False,
    sigma_global_override: Optional[float] = None,
    reference_dale_signs: Optional[np.ndarray] = None,
    config: MouseBrainBiophysicsConfig = DEFAULT_BIOPHYSICS,
) -> Dict[str, Any]:
    """Exact spectral, non-normal amplification, and Lyapunov diagnostics.

    Computes:
    - Spectral abscissa ``max Re(lambda)`` and Henrici departure from normality.
    - Fine-grid + golden-section refined peak transient gain ``sup_{t>=0} ||e^{Jt}||_{2,EE}``
      and steady-state resolvent gain ``||(-J)^{-1}||_2``.
    - Continuous-time Lyapunov steady-state covariance ``C`` under either fixed white noise
      ``Q = I`` (``fixed_noise_q=True``) or two-component state-modulated covariance
      ``Q(eng, aro) = I + sigma_g(eng, aro)^2 u u^T`` (``fixed_noise_q=False``).
    - Exact continuous integrated timescale ``tau_int``, Stage-1-matched discrete 10ms ACF
      timescale ``tau_acf_10ms``, mean global FC, and exact tie-aware Spearman SC-FC.
    - Programmatic Dale violation count on the E/I Jacobian.
    """
    n = connectome.n_regions
    J = connectome.build_ei_jacobian(state, use_local_ei=use_local_ei, config=config)
    ev = np.linalg.eigvals(J)
    abscissa = float(np.max(np.real(ev)))
    hurwitz_stable = bool(abscissa < -1e-6)

    frob2 = float(np.sum(J * J))
    eig2 = float(np.sum(np.abs(ev) ** 2))
    henrici = math.sqrt(max(0.0, frob2 - eig2)) / max(math.sqrt(frob2), 1e-12)
    symmetry_err = float(
        np.linalg.norm(J - J.T, ord="fro")
        / max(float(np.linalg.norm(J, ord="fro")), 1e-12)
    )
    resolvent_gain = (
        float(np.linalg.norm(np.linalg.inv(-J), ord=2))
        if hurwitz_stable
        else float("inf")
    )

    dale_viol: Optional[int] = (
        audit_ei_jacobian_dale_violations(
            J, connectome.dale_signs, reference_dale_signs=reference_dale_signs
        )
        if use_local_ei
        else None
    )

    peak_all, peak_ee, t_peak_ee_ms = _peak_transient_amp_fine(
        J, n, t_max_sec=0.22, n_grid=56
    )

    p = config.eval_state(state)
    if sigma_global_override is not None:
        sg = float(sigma_global_override)
    elif fixed_noise_q:
        sg = 0.0
    else:
        sg = float(p["sigma_global"])

    m = J.shape[0]
    u = np.zeros(m, dtype=np.float64)
    u[:n] = 1.0
    if use_local_ei:
        u[n:] = 0.5
    Q = np.eye(m, dtype=np.float64) + (sg * sg) * np.outer(u, u)

    out: Dict[str, Any] = {
        "n_regions": n,
        "n_states": m,
        "use_local_ei": bool(use_local_ei),
        "fixed_noise_q": bool(fixed_noise_q),
        "engagement": round(float(state.engagement), 4),
        "arousal": round(float(state.arousal), 4),
        "hurwitz_stable": hurwitz_stable,
        "spectral_abscissa_s_inv": round(abscissa, 4),
        "symmetry_rel_err": round(symmetry_err, 6),
        "henrici_nonnormality": round(henrici, 6),
        "resolvent_gain_l2": round(resolvent_gain, 5),
        "peak_transient_amp_all": round(peak_all, 4),
        "peak_transient_amp_ee": round(peak_ee, 4),
        "peak_transient_t_ms": round(t_peak_ee_ms, 2),
        "sigma_global": round(sg, 4),
        "dale_violations": int(dale_viol) if dale_viol is not None else None,
    }

    if hurwitz_stable:
        C = _solve_continuous_lyapunov_numpy(J, Q)
        C_ee = C[:n, :n]
        diag_c = np.maximum(np.diag(C_ee), 1e-12)
        sd = np.sqrt(diag_c)
        FC = C_ee / np.outer(sd, sd)
        iu = np.triu_indices(n, k=1)

        # Exact continuous integrated autocorrelation time tau_int = [(-J)^-1 C]_ii / C_ii
        JinvC = np.linalg.solve(-J, C)
        tau_ms = (np.diag(JinvC)[:n] / diag_c) * 1000.0

        # Stage-1-matched discrete 10ms-binned ACF integral (lags 1..25, cutoff 0.02)
        E10 = _pure_numpy_expm_pade(J * 0.010)
        Ck = C.copy()
        acf_sum = np.zeros(n, dtype=np.float64)
        active_mask = np.ones(n, dtype=bool)
        for _ in range(25):
            Ck = E10 @ Ck
            rho_k = np.diag(Ck)[:n] / diag_c
            active_mask &= rho_k > 0.02
            acf_sum += np.where(active_mask, rho_k, 0.0)
        tau_10ms = acf_sum * 10.0

        struct_sym = (connectome.A_ipsi + connectome.A_ipsi.T)[iu]
        sc_fc_r = _spearman_corr_numpy(struct_sym, FC[iu])

        out.update(
            {
                "mean_tau_ms": round(float(np.mean(tau_ms)), 3),
                "median_tau_ms": round(float(np.median(tau_ms)), 3),
                "mean_tau_acf10ms": round(float(np.mean(tau_10ms)), 3),
                "mean_global_fc": round(float(np.mean(FC[iu])), 5),
                "sc_fc_spearman_r": round(sc_fc_r, 5),
            }
        )
    else:
        out.update(
            {
                "mean_tau_ms": float("nan"),
                "median_tau_ms": float("nan"),
                "mean_tau_acf10ms": float("nan"),
                "mean_global_fc": float("nan"),
                "sc_fc_spearman_r": float("nan"),
            }
        )
    return out


def build_canonical_mouse_connectome(
    scale: str = "core_38",
    *,
    asset_path: Optional[Union[str, Path]] = None,
) -> MouseConnectome:
    """Load the verified Allen Mouse Brain Mesoscale Connectome (Oh et al. 2014).

    Parameters
    ----------
    scale:
        ``"core_38"`` (38 strictly disjoint Steinmetz-aligned regions with CCFv3 3D
        centroids and Harris hierarchy) or ``"whole_213"`` (complete 213-region Allen
        Oh 2014 mouse connectome with curated ISH neurotransmitter polarity).
    """
    if scale not in ("core_38", "whole_213"):
        raise ValueError(
            f"Unsupported mouse connectome scale {scale!r}; expected 'core_38' or 'whole_213'"
        )
    path = (
        Path(asset_path)
        if asset_path is not None
        else default_mouse_connectome_asset_path()
    )
    if not path.is_file():
        raise FileNotFoundError(f"Mouse connectome asset does not exist: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    block = raw[scale]
    reg_entries = block["regions"]
    n = len(reg_entries)

    regions: List[MouseBrainRegion] = []
    dale_signs = np.ones(n, dtype=np.float64)
    is_cortical = np.zeros(n, dtype=bool)
    hierarchy = np.zeros(n, dtype=np.float64)
    centroids = np.zeros((n, 3), dtype=np.float64)
    has_centroids = False

    for i, entry in enumerate(reg_entries):
        c_raw = entry.get("ccf_centroid_mm")
        c_tuple: Optional[Tuple[float, float, float]] = None
        if isinstance(c_raw, (list, tuple)) and len(c_raw) == 3:
            c_tuple = (float(c_raw[0]), float(c_raw[1]), float(c_raw[2]))
            centroids[i] = np.array(c_tuple, dtype=np.float64)
            has_centroids = True
        h_val = entry.get("hierarchy_score")
        hierarchy[i] = float(h_val) if h_val is not None else 0.0
        sign = float(entry["dale_sign"])
        dale_signs[i] = sign
        div = str(entry.get("division", "Other"))
        is_cortical[i] = div in CORTICAL_DIVISIONS
        regions.append(
            MouseBrainRegion(
                index=i,
                acronym=str(entry["acronym"]),
                name=str(entry.get("name", entry["acronym"])),
                division=div,
                neurotransmitter=str(entry.get("neurotransmitter", "glutamate")),
                dale_sign=sign,
                hierarchy_score=float(h_val) if h_val is not None else None,
                ccf_centroid_mm=c_tuple,
                mixed_or_modulatory=entry.get("mixed_or_modulatory"),
            )
        )

    if scale == "core_38":
        W_ipsi_raw = np.asarray(block["W_ipsi"], dtype=np.float64)
        W_contra_raw = np.asarray(block["W_contra"], dtype=np.float64)
    else:
        W_ipsi_raw = np.zeros((n, n), dtype=np.float64)
        W_contra_raw = np.zeros((n, n), dtype=np.float64)
        for edge in block["edges"]:
            src, dst = int(edge[0]), int(edge[1])
            W_ipsi_raw[src, dst] = float(edge[2])
            W_contra_raw[src, dst] = float(edge[3])
    np.fill_diagonal(W_ipsi_raw, 0.0)
    np.fill_diagonal(W_contra_raw, 0.0)

    # Convert Oh [source, target] -> dynamical [post, pre] = W.T, log-compressed & row-normed
    W_i_T = W_ipsi_raw.T
    W_c_T = W_contra_raw.T
    pos_i = W_i_T[W_i_T > 0.0]
    eps_i = float(np.percentile(pos_i, 10)) if pos_i.size > 0 else 1e-4
    A_ipsi = np.where(W_i_T > 0.0, np.log1p(W_i_T / eps_i), 0.0)
    np.fill_diagonal(A_ipsi, 0.0)
    A_ipsi = A_ipsi / np.maximum(A_ipsi.sum(axis=1, keepdims=True), 1e-8)

    pos_c = W_c_T[W_c_T > 0.0]
    eps_c = float(np.percentile(pos_c, 10)) if pos_c.size > 0 else eps_i
    A_contra = np.where(W_c_T > 0.0, np.log1p(W_c_T / eps_c), 0.0)
    np.fill_diagonal(A_contra, 0.0)
    A_contra = A_contra / np.maximum(A_contra.sum(axis=1, keepdims=True), 1e-8)

    A_glu = np.where(dale_signs[None, :] > 0.0, A_ipsi, 0.0)
    A_gaba = np.where(dale_signs[None, :] < 0.0, A_ipsi, 0.0)
    dist_mm = (
        np.linalg.norm(centroids[:, None, :] - centroids[None, :, :], axis=-1)
        if has_centroids
        else np.zeros((n, n), dtype=np.float64)
    )

    return MouseConnectome(
        scale=scale,
        regions=tuple(regions),
        W_ipsi_raw=W_ipsi_raw,
        W_contra_raw=W_contra_raw,
        A_ipsi=A_ipsi,
        A_contra=A_contra,
        A_glu=A_glu,
        A_gaba=A_gaba,
        dale_signs=dale_signs,
        is_cortical=is_cortical,
        distance_mm=dist_mm,
        hierarchy=hierarchy,
        metadata={"sources": raw.get("sources", {}), "asset_path": str(path)},
    )


class SparseSynapticWeights:
    """Pure-NumPy pre-CSR sparse synaptic operator supporting dynamic edge masking."""

    def __init__(
        self,
        indptr: np.ndarray,
        indices: np.ndarray,
        data: np.ndarray,
        pre_signs: np.ndarray,
        pre_region_ids: np.ndarray,
        post_region_ids: np.ndarray,
        pre_hemi_ids: np.ndarray,
        post_hemi_ids: np.ndarray,
        n_neurons: int,
    ) -> None:
        self.indptr = np.asarray(indptr, dtype=np.int32)
        self.indices = np.asarray(indices, dtype=np.int32)
        self.data = np.asarray(data, dtype=np.float32)
        self.pre_signs = np.asarray(pre_signs, dtype=np.float32)
        self.pre_region_ids = np.asarray(pre_region_ids, dtype=np.int32)
        self.post_region_ids = np.asarray(post_region_ids, dtype=np.int32)
        self.pre_hemi_ids = np.asarray(pre_hemi_ids, dtype=np.int8)
        self.post_hemi_ids = np.asarray(post_hemi_ids, dtype=np.int8)
        self.n_neurons = int(n_neurons)

    @property
    def nnz(self) -> int:
        return int(self.data.size)

    def count_dale_violations(self) -> int:
        violations = 0
        for pre_idx in range(self.n_neurons):
            s = int(self.indptr[pre_idx])
            e = int(self.indptr[pre_idx + 1])
            if s >= e:
                continue
            w = self.data[s:e]
            if self.pre_signs[pre_idx] > 0.0:
                violations += int(np.sum(w < -1e-7))
            else:
                violations += int(np.sum(w > 1e-7))
        return violations

    def propagate_spikes(
        self,
        spike_indices: np.ndarray,
        out_current: np.ndarray,
        edge_mask: Optional[np.ndarray] = None,
    ) -> None:
        if spike_indices.size == 0:
            return
        for pre_idx in spike_indices:
            p = int(pre_idx)
            s = int(self.indptr[p])
            e = int(self.indptr[p + 1])
            if s < e:
                w = self.data[s:e]
                if edge_mask is not None:
                    w = w * edge_mask[s:e]
                np.add.at(out_current, self.indices[s:e], w)


class MouseWholeBrainSimulator:
    """Whole-brain mouse connectome simulator supporting both ``rate_ei`` and ``spiking_lif``.

    - ``dynamics="rate_ei"``: Bilateral RK2 dual-population (projection + local PV/FS)
      balanced E/I simulator whose resting fixed-point linearization is IDENTICAL to
      ``connectome.build_ei_jacobian(state)``, with per-edge CCFv3 axonal conduction
      delays, strict 0-Dale-violation local & long-range synapses, and full support for
      optogenetics, pathway severing, efference-copy cuts, and observer assimilation.
    - ``dynamics="spiking_lif"``: Bilateral Dale-compliant leaky integrate-and-fire spiking
      network (``neurons_per_region`` per hemisphere, 80% projection / 20% local PV/FS)
      with ``dt``-invariant noise, physiological spontaneous/evoked firing (~12-22 Hz), and
      CSR edge-masking support for ``efference_copy_cut`` and structural ``sever_*`` cuts.
    """

    def __init__(
        self,
        connectome: Optional[MouseConnectome] = None,
        *,
        dynamics: str = "rate_ei",
        bilateral: bool = True,
        dt_sec: float = 0.002,
        neurons_per_region: int = 20,
        axon_velocity_m_s: float = 1.2,
        noise_std: float = 0.035,
        seed: int = 7,
        biophysics: MouseBrainBiophysicsConfig = DEFAULT_BIOPHYSICS,
        strict_regions: bool = False,
        plasticity: Optional[DaleStriatalPlasticityConfig] = None,
    ) -> None:
        if dynamics not in ("rate_ei", "spiking_lif"):
            raise ValueError(
                f"Unknown dynamics {dynamics!r}; expected 'rate_ei' or 'spiking_lif'"
            )
        dt_val = float(dt_sec)
        if not math.isfinite(dt_val) or dt_val <= 0.0 or dt_val > 0.005:
            raise ValueError(
                f"dt_sec must be finite and in (0, 0.005] for numerical stability, got {dt_sec}"
            )
        if (
            not math.isfinite(float(axon_velocity_m_s))
            or float(axon_velocity_m_s) <= 0.0
        ):
            raise ValueError(f"axon_velocity_m_s must be > 0, got {axon_velocity_m_s}")
        if not math.isfinite(float(noise_std)) or float(noise_std) < 0.0:
            raise ValueError(f"noise_std must be finite and >= 0, got {noise_std}")
        if int(neurons_per_region) < 5:
            raise ValueError(
                f"neurons_per_region must be >= 5, got {neurons_per_region}"
            )

        self.connectome = connectome or build_canonical_mouse_connectome("core_38")
        self.dynamics = dynamics
        self.bilateral = bool(bilateral)
        self.n_hemi = 2 if self.bilateral else 1
        self.dt_sec = dt_val
        self.axon_velocity_m_s = float(axon_velocity_m_s)
        self.noise_std = float(noise_std)
        self.seed = int(seed)
        self.biophysics = biophysics
        self.strict_regions = bool(strict_regions)
        self.plasticity_config = plasticity
        self.plasticity_enabled = bool(plasticity is not None and plasticity.enabled)
        self.rng = np.random.default_rng(self.seed)

        self.n_reg = self.connectome.n_regions
        self.a2i = self.connectome.region_index()
        self.d_glu = (self.connectome.dale_signs > 0.0).astype(np.float64)
        self.d_gaba = (self.connectome.dale_signs < 0.0).astype(np.float64)

        # Real per-edge CCFv3 axonal conduction delays (substeps)
        dist_m = self.connectome.distance_mm * 1e-3
        if np.any(dist_m > 0.0):
            delay_s = np.where(
                self.connectome.A_ipsi > 0.0, dist_m / self.axon_velocity_m_s, 0.0
            )
            self._delay_steps = np.where(
                self.connectome.A_ipsi > 0.0,
                np.clip(np.round(delay_s / self.dt_sec).astype(np.int32), 1, 8),
                0,
            )
            self._max_delay = max(1, int(self._delay_steps.max()))
        else:
            self._delay_steps = np.where(self.connectome.A_ipsi > 0.0, 1, 0).astype(
                np.int32
            )
            self._max_delay = 1
        self._unique_delays = tuple(
            int(d) for d in np.unique(self._delay_steps) if int(d) > 0
        )
        # Precompute immutable per-delay connectivity slices (bit-exact fast path)
        self._delay_slices: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for d_bin in self._unique_delays:
            dm = (self._delay_steps == d_bin).astype(np.float64)
            glu_d = (self.connectome.A_glu * dm).copy()
            gaba_d = (self.connectome.A_gaba * dm).copy()
            dm.flags.writeable = False
            glu_d.flags.writeable = False
            gaba_d.flags.writeable = False
            self._delay_slices[d_bin] = (dm, glu_d, gaba_d)
        self._ones_mask = np.ones(
            (self.n_hemi, self.n_reg, self.n_reg), dtype=np.float64
        )
        self._ones_mask.flags.writeable = False
        self._zero_opto = np.zeros((self.n_hemi, self.n_reg), dtype=np.float64)
        self._zero_opto.flags.writeable = False
        self._ones_silence = np.ones((self.n_hemi, self.n_reg), dtype=np.float64)
        self._ones_silence.flags.writeable = False

        # Precompute contralateral GLU / GABA matrices
        signs = self.connectome.dale_signs
        self._A_contra_glu = np.where(
            signs[None, :] > 0.0, self.connectome.A_contra, 0.0
        )
        self._A_contra_gaba = np.where(
            signs[None, :] < 0.0, self.connectome.A_contra, 0.0
        )

        # Physiological resting equilibrium rates: low cortical spontaneous baseline (~3-5 Hz)
        # vs. tonically active GABAergic/midbrain pacemaker nuclei (SNr ~60 Hz, GPe, MRN).
        self._tonic_base = np.where(self.connectome.is_cortical, 0.12, 0.20).astype(
            np.float64
        )
        for acr, base_v in (
            ("SNr", 0.72),
            ("GPe", 0.55),
            ("MRN", 0.42),
            ("SCm", 0.24),
            ("MOp", 0.14),
            ("MOs", 0.14),
        ):
            if acr in self.a2i:
                self._tonic_base[self.a2i[acr]] = base_v
        self._tonic_i_base = np.full(self.n_reg, 0.20, dtype=np.float64)

        # State vectors: (n_hemi, n_reg)
        self.r_e = np.tile(self._tonic_base[None, :], (self.n_hemi, 1))
        self.r_i = np.tile(self._tonic_i_base[None, :], (self.n_hemi, 1))
        self._history_e = np.tile(self.r_e[None, :, :], (self._max_delay + 1, 1, 1))
        self._hist_ptr = 0
        self.time_sec = 0.0
        self.total_spikes = 0

        # Spiking LIF state (lazy build when dynamics == "spiking_lif")
        self.neurons_per_region = int(neurons_per_region)
        self._spiking_ready = False
        self._n_spiking = 0
        self._v_mem: Optional[np.ndarray] = None
        self._i_syn: Optional[np.ndarray] = None
        self._refrac: Optional[np.ndarray] = None
        self._W_spiking: Optional[SparseSynapticWeights] = None
        self._rate_ema: Optional[np.ndarray] = None
        self._rate_ema_i: Optional[np.ndarray] = None
        self._n_e_per_reg = 0
        self._n_i_per_reg = 0
        self._proj_mask_flat: Optional[np.ndarray] = None
        if self.dynamics == "spiking_lif":
            self._build_spiking_network()

        # Opt-in Dale-compliant D1/D2 striatal plasticity & motor-gating state
        self._cp_idx: Optional[int] = self.a2i.get("CP")
        self._gpe_idx: Optional[int] = self.a2i.get("GPe")
        self._snr_idx: Optional[int] = self.a2i.get("SNr")
        self._scm_idx: Optional[int] = self.a2i.get("SCm")
        self._mrn_idx: Optional[int] = self.a2i.get("MRN")
        self._th_idx: Optional[int] = self.a2i.get("TH")
        self._md_idx: Optional[int] = self.a2i.get("MD")
        self._mos_idx: Optional[int] = self.a2i.get("MOs")
        self._n_channels: int = (
            int(self.plasticity_config.n_channels)
            if self.plasticity_enabled and self.plasticity_config is not None
            else 1
        )
        self._ctx_cp_mask: np.ndarray = np.zeros(self.n_reg, dtype=np.float64)
        self._ctx_mos_mask: np.ndarray = np.zeros(self.n_reg, dtype=np.float64)
        self._W_ctx_d1_init: Optional[np.ndarray] = None
        self._W_ctx_d2_init: Optional[np.ndarray] = None
        self.W_ctx_d1: Optional[np.ndarray] = None
        self.W_ctx_d2: Optional[np.ndarray] = None
        self.W_ctx_mos: Optional[np.ndarray] = None
        self.r_d1: Optional[np.ndarray] = None
        self.r_d2: Optional[np.ndarray] = None
        self._elig_d1: Optional[np.ndarray] = None
        self._elig_d2: Optional[np.ndarray] = None
        self._elig_ctx_mos: Optional[np.ndarray] = None
        self._active_channel_mask: Optional[np.ndarray] = None
        self._last_dopamine_rpe: float = 0.0
        self._rpe_update_count: int = 0
        if self.plasticity_enabled:
            self._init_striatal_plasticity()

    def _init_striatal_plasticity(self) -> None:
        """Initialize Dale-compliant corticostriatal D1/D2 and Ctx->MOs plastic weights."""
        assert self.plasticity_config is not None
        cfg = self.plasticity_config
        n_ch = int(cfg.n_channels)
        self._n_channels = n_ch

        if self._cp_idx is not None:
            cp_glu = self.connectome.A_glu[self._cp_idx, :]
            self._ctx_cp_mask = ((cp_glu > 1e-6) & self.connectome.is_cortical).astype(
                np.float64
            )
            w_base = np.where(
                self._ctx_cp_mask > 0.0, cp_glu * float(cfg.baseline_w_scale), 0.0
            )
        else:
            self._ctx_cp_mask = np.zeros(self.n_reg, dtype=np.float64)
            w_base = np.zeros(self.n_reg, dtype=np.float64)

        if self._mos_idx is not None:
            mos_glu = self.connectome.A_glu[self._mos_idx, :]
            self._ctx_mos_mask = (
                (mos_glu > 1e-6) & self.connectome.is_cortical
            ).astype(np.float64)
        else:
            self._ctx_mos_mask = np.zeros(self.n_reg, dtype=np.float64)

        w_d1 = np.tile(w_base[None, None, :], (self.n_hemi, n_ch, 1))
        w_d2 = np.tile(w_base[None, None, :], (self.n_hemi, n_ch, 1))
        if n_ch > 1:
            p_rng = np.random.default_rng(self.seed + 7919)
            het1 = p_rng.uniform(0.88, 1.12, size=(self.n_hemi, n_ch, self.n_reg))
            het2 = p_rng.uniform(0.88, 1.12, size=(self.n_hemi, n_ch, self.n_reg))
            w_d1 = w_d1 * het1
            w_d2 = w_d2 * het2

        wmax = float(cfg.max_plastic_weight)
        np.clip(w_d1, 0.0, wmax, out=w_d1)
        np.clip(w_d2, 0.0, wmax, out=w_d2)

        self._W_ctx_d1_init = w_d1.copy()
        self._W_ctx_d2_init = w_d2.copy()
        self.W_ctx_d1 = w_d1.copy()
        self.W_ctx_d2 = w_d2.copy()
        self.W_ctx_mos = np.zeros((self.n_hemi, self.n_reg), dtype=np.float64)
        self.r_d1 = np.zeros((self.n_hemi, n_ch), dtype=np.float64)
        self.r_d2 = np.zeros((self.n_hemi, n_ch), dtype=np.float64)
        self._elig_d1 = np.zeros((self.n_hemi, n_ch, self.n_reg), dtype=np.float64)
        self._elig_d2 = np.zeros((self.n_hemi, n_ch, self.n_reg), dtype=np.float64)
        self._elig_ctx_mos = np.zeros((self.n_hemi, self.n_reg), dtype=np.float64)
        self._active_channel_mask = np.ones((self.n_hemi, n_ch), dtype=np.float64)
        self._last_dopamine_rpe = 0.0
        self._rpe_update_count = 0

    @property
    def tonic_base(self) -> np.ndarray:
        """Read-only view of resting equilibrium rates per region."""
        view = self._tonic_base.view()
        view.flags.writeable = False
        return view

    def set_active_striatal_channel(
        self, channel: Optional[int] = None, *, hemisphere: str = "bilateral"
    ) -> None:
        """Select which striatal action channel receives postsynaptic eligibility gating."""
        if not self.plasticity_enabled or self._active_channel_mask is None:
            return
        if channel is None:
            self._active_channel_mask.fill(1.0)
            return
        ch = int(channel)
        if not (0 <= ch < self._n_channels):
            raise ValueError(f"channel must be in [0, {self._n_channels}), got {ch}")
        self._active_channel_mask.fill(0.0)
        for h in self._hemis_for(hemisphere):
            self._active_channel_mask[h, ch] = 1.0

    def get_striatal_channel_drives(self) -> np.ndarray:
        """Return net D1 - D2 striatal action-selection drives per channel (n_hemi, n_ch)."""
        if not self.plasticity_enabled or self.r_d1 is None or self.r_d2 is None:
            return np.zeros((self.n_hemi, 1), dtype=np.float64)
        assert self.plasticity_config is not None
        if self.plasticity_config.enable_d2_indirect:
            return (self.r_d1 - self.r_d2).copy()
        return self.r_d1.copy()

    def apply_dopamine_rpe(
        self,
        delta_da: Union[float, Sequence[float], np.ndarray],
        *,
        channel: Optional[int] = None,
        update_ctx_mos: bool = True,
        apply_decay: bool = True,
    ) -> Dict[str, Any]:
        """Apply three-factor Dale-compliant dopamine RPE plasticity update.

        Follows canonical D1/D2 opponent plasticity (Shen et al. 2008):
        ``ΔW_D1 = +η_D1 · δ_DA · e_D1``, ``ΔW_D2 = -η_D2 · δ_DA · e_D2``,
        ``ΔW_Ctx->MOs = +η_ctx · δ_DA · e_Ctx->MOs``.
        When ``enforce_dale=True``, all glutamatergic weights remain strictly ``>= 0``.
        """
        if not self.plasticity_enabled or self.plasticity_config is None:
            return {
                "delta_da": 0.0,
                "d1_norm_delta": 0.0,
                "d2_norm_delta": 0.0,
                "dale_violations": int(self.count_dale_violations()),
            }
        assert (
            self.W_ctx_d1 is not None
            and self.W_ctx_d2 is not None
            and self.W_ctx_mos is not None
            and self._W_ctx_d1_init is not None
            and self._W_ctx_d2_init is not None
            and self._elig_d1 is not None
            and self._elig_d2 is not None
            and self._elig_ctx_mos is not None
        )
        cfg = self.plasticity_config
        if isinstance(delta_da, bool):
            raise TypeError("delta_da must be numeric, not bool")
        if isinstance(delta_da, (int, float, np.number)):
            da_vec = np.full(self.n_hemi, float(delta_da), dtype=np.float64)
        else:
            da_vec = np.asarray(delta_da, dtype=np.float64).ravel()
            if da_vec.size == 1:
                da_vec = np.full(self.n_hemi, float(da_vec[0]), dtype=np.float64)
            elif da_vec.size != self.n_hemi:
                raise ValueError(
                    f"delta_da must be scalar or length {self.n_hemi}, got {da_vec.size}"
                )
        if not np.all(np.isfinite(da_vec)):
            raise ValueError(f"Non-finite delta_da: {da_vec!r}")

        ch_mask = np.ones((self.n_hemi, self._n_channels, 1), dtype=np.float64)
        if channel is not None:
            ch = int(channel)
            if not (0 <= ch < self._n_channels):
                raise ValueError(
                    f"channel must be in [0, {self._n_channels}), got {ch}"
                )
            ch_mask.fill(0.0)
            ch_mask[:, ch, :] = 1.0

        prev_d1 = self.W_ctx_d1.copy()
        prev_d2 = self.W_ctx_d2.copy()

        da_3d = da_vec[:, None, None]
        self.W_ctx_d1 += float(cfg.eta_d1) * da_3d * self._elig_d1 * ch_mask
        if cfg.enable_d2_indirect:
            self.W_ctx_d2 -= float(cfg.eta_d2) * da_3d * self._elig_d2 * ch_mask
        if update_ctx_mos and float(cfg.eta_ctx_mos) > 0.0:
            self.W_ctx_mos += (
                float(cfg.eta_ctx_mos) * da_vec[:, None] * self._elig_ctx_mos
            )

        if apply_decay and float(cfg.w_decay) > 0.0:
            wd = float(cfg.w_decay)
            self.W_ctx_d1 += wd * (self._W_ctx_d1_init - self.W_ctx_d1)
            if cfg.enable_d2_indirect:
                self.W_ctx_d2 += wd * (self._W_ctx_d2_init - self.W_ctx_d2)
            self.W_ctx_mos *= max(0.0, 1.0 - wd)

        # Restrict strictly to existing Allen glutamatergic anatomical connections
        self.W_ctx_d1 *= self._ctx_cp_mask[None, None, :]
        self.W_ctx_d2 *= self._ctx_cp_mask[None, None, :]
        self.W_ctx_mos *= self._ctx_mos_mask[None, :]

        wmax = float(cfg.max_plastic_weight)
        if cfg.enforce_dale:
            np.clip(self.W_ctx_d1, 0.0, wmax, out=self.W_ctx_d1)
            np.clip(self.W_ctx_d2, 0.0, wmax, out=self.W_ctx_d2)
            np.clip(self.W_ctx_mos, 0.0, wmax, out=self.W_ctx_mos)
        else:
            np.clip(self.W_ctx_d1, -wmax, wmax, out=self.W_ctx_d1)
            np.clip(self.W_ctx_d2, -wmax, wmax, out=self.W_ctx_d2)
            np.clip(self.W_ctx_mos, -wmax, wmax, out=self.W_ctx_mos)

        self._last_dopamine_rpe = float(np.mean(da_vec))
        self._rpe_update_count += 1
        return {
            "delta_da": self._last_dopamine_rpe,
            "d1_norm_delta": float(np.linalg.norm(self.W_ctx_d1 - prev_d1)),
            "d2_norm_delta": float(np.linalg.norm(self.W_ctx_d2 - prev_d2)),
            "dale_violations": int(self.count_dale_violations()),
        }

    def plasticity_summary(self) -> Dict[str, Any]:
        """Return interpretable summary of learned D1/D2 corticostriatal & Ctx->MOs weights."""
        if (
            not self.plasticity_enabled
            or self.W_ctx_d1 is None
            or self.W_ctx_d2 is None
        ):
            return {"enabled": False}
        assert self.W_ctx_mos is not None
        d1_mean = np.mean(self.W_ctx_d1, axis=(0, 1))
        d2_mean = np.mean(self.W_ctx_d2, axis=(0, 1))
        mos_mean = np.mean(self.W_ctx_mos, axis=0)
        per_region: Dict[str, Dict[str, float]] = {}
        for r in self.connectome.regions:
            if self._ctx_cp_mask[r.index] > 0.0 or self._ctx_mos_mask[r.index] > 0.0:
                per_region[r.acronym] = {
                    "w_d1": round(float(d1_mean[r.index]), 5),
                    "w_d2": round(float(d2_mean[r.index]), 5),
                    "w_d1_minus_d2": round(
                        float(d1_mean[r.index] - d2_mean[r.index]), 5
                    ),
                    "w_ctx_mos_delta": round(float(mos_mean[r.index]), 5),
                }
        return {
            "enabled": True,
            "n_channels": int(self._n_channels),
            "rpe_updates": int(self._rpe_update_count),
            "dale_violations": int(self.count_dale_violations()),
            "per_region": per_region,
        }

    @property
    def n_spiking_neurons(self) -> int:
        return int(self._n_spiking)

    @property
    def n_spiking_synapses(self) -> int:
        return int(self._W_spiking.nnz) if self._W_spiking is not None else 0

    def _build_spiking_network(self) -> None:
        """Build bilateral Dale-compliant sparse LIF network calibrated to ~12-22 Hz."""
        npr = self.neurons_per_region
        n_e = max(4, int(round(0.8 * npr)))
        n_i = max(1, npr - n_e)
        self._n_e_per_reg = n_e
        self._n_i_per_reg = n_i
        n_tot = self.n_hemi * self.n_reg * npr
        self._n_spiking = n_tot

        pre_signs = np.ones(n_tot, dtype=np.float32)
        proj_mask = np.zeros(n_tot, dtype=bool)
        for h in range(self.n_hemi):
            for r in range(self.n_reg):
                base = (h * self.n_reg + r) * npr
                sign_r = float(self.connectome.dale_signs[r])
                pre_signs[base : base + n_e] = sign_r
                proj_mask[base : base + n_e] = True
                pre_signs[base + n_e : base + npr] = -1.0
        self._proj_mask_flat = proj_mask

        indptr = np.zeros(n_tot + 1, dtype=np.int32)
        idx_chunks: List[np.ndarray] = []
        val_chunks: List[np.ndarray] = []
        pre_reg_chunks: List[np.ndarray] = []
        post_reg_chunks: List[np.ndarray] = []
        pre_hemi_chunks: List[np.ndarray] = []
        post_hemi_chunks: List[np.ndarray] = []
        rng = np.random.default_rng(self.seed + 101)

        A_i = self.connectome.A_ipsi
        A_c = self.connectome.A_contra
        signs = self.connectome.dale_signs

        cursor = 0
        for h in range(self.n_hemi):
            for r in range(self.n_reg):
                base_pre = (h * self.n_reg + r) * npr
                proj_sign = float(signs[r])

                # 1. Projection neurons (0 .. n_e-1): local + long-range Dale-signed
                out_i = np.flatnonzero(A_i[:, r] > 1e-4)
                out_c = (
                    np.flatnonzero(A_c[:, r] > 1e-4)
                    if self.n_hemi == 2
                    else np.empty(0, dtype=int)
                )
                for loc_u in range(n_e):
                    pre_id = base_pre + loc_u
                    tgts: List[int] = []
                    ws: List[float] = []
                    p_regs: List[int] = []
                    p_hemis: List[int] = []

                    # Local recurrence: strictly obeys proj_sign (O(1/n_e) balanced AI scaling!)
                    scale_e = 1.0 / max(1.0, float(n_e))
                    if proj_sign > 0.0:
                        for v in range(n_e):
                            if v != loc_u:
                                tgts.append(base_pre + v)
                                ws.append(float(rng.uniform(0.16, 0.24)) * scale_e)
                                p_regs.append(r)
                                p_hemis.append(h)
                        for v in range(n_i):
                            tgts.append(base_pre + n_e + v)
                            ws.append(float(rng.uniform(0.95, 1.25)) * scale_e)
                            p_regs.append(r)
                            p_hemis.append(h)
                    else:
                        # GABAergic local inhibitory collaterals (MSN->MSN / pallidal)
                        for v in range(n_e):
                            if v != loc_u:
                                tgts.append(base_pre + v)
                                ws.append(-float(rng.uniform(0.16, 0.24)) * scale_e)
                                p_regs.append(r)
                                p_hemis.append(h)

                    # Ipsilateral long-range projections (projection -> target E + FF-PV I)
                    for dst in out_i:
                        w_base = float(A_i[dst, r]) * 4.2 * scale_e
                        base_dst = (h * self.n_reg + int(dst)) * npr
                        for v in range(n_e):
                            tgts.append(base_dst + v)
                            ws.append(
                                proj_sign * w_base * float(rng.uniform(0.88, 1.12))
                            )
                            p_regs.append(int(dst))
                            p_hemis.append(h)
                        if proj_sign > 0.0:
                            for v in range(n_i):
                                tgts.append(base_dst + n_e + v)
                                ws.append(
                                    0.58 * w_base * float(rng.uniform(0.88, 1.12))
                                )
                                p_regs.append(int(dst))
                                p_hemis.append(h)

                    # Contralateral callosal projections
                    if self.n_hemi == 2 and out_c.size > 0:
                        oh = 1 - h
                        for dst in out_c:
                            w_base = float(A_c[dst, r]) * 0.42 * scale_e
                            base_dst = (oh * self.n_reg + int(dst)) * npr
                            for v in range(0, n_e, 2):
                                tgts.append(base_dst + v)
                                ws.append(proj_sign * w_base)
                                p_regs.append(int(dst))
                                p_hemis.append(oh)

                    if tgts:
                        m_e = len(tgts)
                        idx_chunks.append(np.asarray(tgts, dtype=np.int32))
                        val_chunks.append(np.asarray(ws, dtype=np.float32))
                        pre_reg_chunks.append(np.full(m_e, r, dtype=np.int32))
                        post_reg_chunks.append(np.asarray(p_regs, dtype=np.int32))
                        pre_hemi_chunks.append(np.full(m_e, h, dtype=np.int8))
                        post_hemi_chunks.append(np.asarray(p_hemis, dtype=np.int8))
                        cursor += m_e
                    indptr[pre_id + 1] = cursor

                # 2. Local PV/FS interneurons (n_e .. npr-1): local FS -| E and FS -| FS
                scale_i = 1.0 / max(1.0, float(n_i))
                for loc_u in range(n_i):
                    pre_id = base_pre + n_e + loc_u
                    tgts = [base_pre + v for v in range(n_e)]
                    ws = [-float(rng.uniform(2.0, 2.4)) * scale_i for _ in range(n_e)]
                    for v in range(n_i):
                        if v != loc_u:
                            tgts.append(base_pre + n_e + v)
                            ws.append(-float(rng.uniform(0.35, 0.45)) * scale_i)
                    m_e = len(tgts)
                    idx_chunks.append(np.asarray(tgts, dtype=np.int32))
                    val_chunks.append(np.asarray(ws, dtype=np.float32))
                    pre_reg_chunks.append(np.full(m_e, r, dtype=np.int32))
                    post_reg_chunks.append(np.full(m_e, r, dtype=np.int32))
                    pre_hemi_chunks.append(np.full(m_e, h, dtype=np.int8))
                    post_hemi_chunks.append(np.full(m_e, h, dtype=np.int8))
                    cursor += m_e
                    indptr[pre_id + 1] = cursor

        indices = (
            np.concatenate(idx_chunks) if idx_chunks else np.zeros(0, dtype=np.int32)
        )
        data = (
            np.concatenate(val_chunks) if val_chunks else np.zeros(0, dtype=np.float32)
        )
        pre_reg_ids = (
            np.concatenate(pre_reg_chunks)
            if pre_reg_chunks
            else np.zeros(0, dtype=np.int32)
        )
        post_reg_ids = (
            np.concatenate(post_reg_chunks)
            if post_reg_chunks
            else np.zeros(0, dtype=np.int32)
        )
        pre_hemi_ids = (
            np.concatenate(pre_hemi_chunks)
            if pre_hemi_chunks
            else np.zeros(0, dtype=np.int8)
        )
        post_hemi_ids = (
            np.concatenate(post_hemi_chunks)
            if post_hemi_chunks
            else np.zeros(0, dtype=np.int8)
        )

        self._W_spiking = SparseSynapticWeights(
            indptr,
            indices,
            data,
            pre_signs,
            pre_reg_ids,
            post_reg_ids,
            pre_hemi_ids,
            post_hemi_ids,
            n_tot,
        )
        self._v_mem = self.rng.uniform(0.0, 0.65, size=n_tot).astype(np.float32)
        self._i_syn = np.zeros(n_tot, dtype=np.float32)
        self._refrac = np.zeros(n_tot, dtype=np.int32)
        self._rate_ema = self.r_e.copy()
        self._rate_ema_i = self.r_i.copy()
        self._spiking_ready = True

    def count_dale_violations(
        self,
        *,
        reference_connectome: Optional[MouseConnectome] = None,
    ) -> int:
        """Audit Dale's law compliance in BOTH ``rate_ei`` and ``spiking_lif`` modes."""
        ref_signs = (
            reference_connectome.dale_signs
            if reference_connectome is not None
            else None
        )
        if self.dynamics == "spiking_lif" and self._W_spiking is not None:
            viol = self._W_spiking.count_dale_violations()
            if ref_signs is not None:
                # Also verify region polarity matches reference biological signs
                viol += int(
                    np.sum(np.sign(self.connectome.dale_signs) != np.sign(ref_signs))
                )
            viol += self._count_plasticity_dale_violations(ref_signs=ref_signs)
            return viol
        # Audit the exact 2n x 2n E/I Jacobian for rate_ei!
        J = self.connectome.build_ei_jacobian(
            MouseBrainState(), use_local_ei=True, config=self.biophysics
        )
        viol = audit_ei_jacobian_dale_violations(
            J, self.connectome.dale_signs, reference_dale_signs=ref_signs
        )
        # Also verify contralateral matrices obey Dale signs
        if ref_signs is not None:
            for j in range(self.n_reg):
                if ref_signs[j] > 0.0 and np.any(self._A_contra_gaba[:, j] > 1e-12):
                    viol += 1
                if ref_signs[j] < 0.0 and np.any(self._A_contra_glu[:, j] > 1e-12):
                    viol += 1
        viol += self._count_plasticity_dale_violations(ref_signs=ref_signs)
        return viol

    def _count_plasticity_dale_violations(
        self, *, ref_signs: Optional[np.ndarray] = None
    ) -> int:
        """Audit sign compliance of all plastic glutamatergic corticostriatal & Ctx->MOs weights."""
        if not self.plasticity_enabled:
            return 0
        expected_signs = (
            np.asarray(ref_signs, dtype=np.float64)
            if ref_signs is not None
            else self.connectome.dale_signs
        )
        viol = 0
        if self.W_ctx_d1 is not None:
            viol += int(np.sum(self.W_ctx_d1 * expected_signs[None, None, :] < -1e-9))
        if self.W_ctx_d2 is not None:
            viol += int(np.sum(self.W_ctx_d2 * expected_signs[None, None, :] < -1e-9))
        if self.W_ctx_mos is not None and self._mos_idx is not None:
            base_mos = self.connectome.A_glu[self._mos_idx, :]
            eff_mos = base_mos[None, :] + self.W_ctx_mos
            viol += int(np.sum(eff_mos * expected_signs[None, :] < -1e-9))
        return viol

    def reset(
        self, *, seed: Optional[int] = None, reset_plasticity: bool = False
    ) -> None:
        if seed is not None:
            self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.r_e = np.tile(self._tonic_base[None, :], (self.n_hemi, 1))
        self.r_i = np.tile(self._tonic_i_base[None, :], (self.n_hemi, 1))
        self._history_e = np.tile(self.r_e[None, :, :], (self._max_delay + 1, 1, 1))
        self._hist_ptr = 0
        self.time_sec = 0.0
        self.total_spikes = 0
        if self._spiking_ready and self._v_mem is not None:
            self._v_mem[:] = self.rng.uniform(0.0, 0.65, size=self._n_spiking).astype(
                np.float32
            )
            self._i_syn.fill(0.0)
            self._refrac.fill(0)
            self._rate_ema[:] = self.r_e
            self._rate_ema_i[:] = self.r_i
        if self.plasticity_enabled:
            if reset_plasticity:
                self._init_striatal_plasticity()
            else:
                if self.r_d1 is not None:
                    self.r_d1.fill(0.0)
                if self.r_d2 is not None:
                    self.r_d2.fill(0.0)
                if self._elig_d1 is not None:
                    self._elig_d1.fill(0.0)
                if self._elig_d2 is not None:
                    self._elig_d2.fill(0.0)
                if self._elig_ctx_mos is not None:
                    self._elig_ctx_mos.fill(0.0)
                if self._active_channel_mask is not None:
                    self._active_channel_mask.fill(1.0)

    def _hemis_for(self, hemisphere: str) -> List[int]:
        if not self.bilateral:
            return [0]
        if hemisphere == "left":
            return [0]
        if hemisphere == "right":
            return [1]
        if hemisphere == "bilateral":
            return [0, 1]
        raise ValueError(f"Unsupported hemisphere {hemisphere!r}")

    def _compute_structural_masks(
        self,
        perturbations: Sequence[OptogeneticPerturbation],
        *,
        efference_copy_cut: bool,
        t_sec: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute per-hemisphere ipsilateral & contralateral edge masks ``(n_hemi, n, n)``."""
        if not efference_copy_cut and not any(
            p.mode in ("sever_outgoing", "sever_incoming", "sever_edge")
            and p.is_active_at(t_sec)
            for p in perturbations
        ):
            return self._ones_mask, self._ones_mask
        ipsi_mask = np.ones((self.n_hemi, self.n_reg, self.n_reg), dtype=np.float64)
        contra_mask = np.ones((self.n_hemi, self.n_reg, self.n_reg), dtype=np.float64)

        if efference_copy_cut:
            # Sever strictly motor-to-sensory corollary-discharge projections
            # (MOs/MOp/SCm -> SENSORY_RECEPTOR_TARGETS) without amputating
            # peripheral reafference hub MRN or striatal CP -> SNr routing.
            src_ids = [self.a2i[s] for s in MOTOR_BROADCAST_SOURCES if s in self.a2i]
            sens_ids = [self.a2i[t] for t in SENSORY_RECEPTOR_TARGETS if t in self.a2i]
            for h in range(self.n_hemi):
                for si in src_ids:
                    for di in sens_ids:
                        ipsi_mask[h, di, si] = 0.0
                        contra_mask[h, di, si] = 0.0

        for p in perturbations:
            if not p.is_active_at(t_sec):
                continue
            if p.mode not in ("sever_outgoing", "sever_incoming", "sever_edge"):
                continue
            if p.region not in self.a2i:
                if self.strict_regions:
                    raise KeyError(f"Unknown perturbation region {p.region!r}")
                continue
            src_i = self.a2i[p.region]
            keep = max(0.0, 1.0 - float(p.strength))
            for h in self._hemis_for(p.hemisphere):
                if p.mode == "sever_outgoing":
                    ipsi_mask[h, :, src_i] *= keep
                    contra_mask[h, :, src_i] *= keep
                elif p.mode == "sever_incoming":
                    ipsi_mask[h, src_i, :] *= keep
                    if self.n_hemi == 2:
                        contra_mask[1 - h, src_i, :] *= keep
                    else:
                        contra_mask[h, src_i, :] *= keep
                elif p.mode == "sever_edge":
                    if p.target_post_region in self.a2i:
                        dst_i = self.a2i[p.target_post_region]
                        ipsi_mask[h, dst_i, src_i] *= keep
                        contra_mask[h, dst_i, src_i] *= keep
                    elif self.strict_regions:
                        raise KeyError(
                            f"Unknown target_post_region {p.target_post_region!r}"
                        )

        return ipsi_mask, contra_mask

    def _compute_spiking_edge_mask(
        self,
        ipsi_mask: np.ndarray,
        contra_mask: np.ndarray,
    ) -> Optional[np.ndarray]:
        if ipsi_mask is self._ones_mask and contra_mask is self._ones_mask:
            return None
        if np.all(ipsi_mask == 1.0) and np.all(contra_mask == 1.0):
            return None
        W = self._W_spiking
        assert W is not None
        same_h = W.pre_hemi_ids == W.post_hemi_ids
        out = np.ones(W.nnz, dtype=np.float32)
        if np.any(same_h):
            out[same_h] = ipsi_mask[
                W.pre_hemi_ids[same_h],
                W.post_region_ids[same_h],
                W.pre_region_ids[same_h],
            ].astype(np.float32)
        if np.any(~same_h):
            out[~same_h] = contra_mask[
                W.pre_hemi_ids[~same_h],
                W.post_region_ids[~same_h],
                W.pre_region_ids[~same_h],
            ].astype(np.float32)
        return out

    def _parse_sensory_inputs(
        self,
        sensory_inputs: Optional[
            Union[Mapping[str, float], Mapping[str, Mapping[str, float]], np.ndarray]
        ],
    ) -> np.ndarray:
        ext = np.zeros((self.n_hemi, self.n_reg), dtype=np.float64)
        if sensory_inputs is None:
            return ext
        if isinstance(sensory_inputs, np.ndarray):
            arr = np.asarray(sensory_inputs, dtype=np.float64)
            if not np.all(np.isfinite(arr)):
                raise ValueError("sensory_inputs array contains NaN or Inf")
            if arr.ndim == 1:
                if arr.shape[0] != self.n_reg:
                    raise ValueError(
                        f"1D sensory_inputs must have length {self.n_reg}, got {arr.shape[0]}"
                    )
                ext[:, :] = arr[None, :]
            elif arr.ndim == 2:
                if arr.shape != (self.n_hemi, self.n_reg):
                    raise ValueError(
                        f"2D sensory_inputs must have shape {(self.n_hemi, self.n_reg)}, "
                        f"got {arr.shape}"
                    )
                ext[:, :] = arr
            else:
                raise ValueError(
                    f"sensory_inputs array must be 1D or 2D, got ndim={arr.ndim}"
                )
            return ext

        if "left" in sensory_inputs or "right" in sensory_inputs:
            for h_key, h_idx in (("left", 0), ("right", 1)):
                if h_idx >= self.n_hemi:
                    continue
                sub = sensory_inputs.get(h_key, {})
                if isinstance(sub, Mapping):
                    for acr, val in sub.items():
                        fv = float(val)
                        if not math.isfinite(fv):
                            raise ValueError(
                                f"Non-finite sensory input {fv!r} for {h_key}.{acr}"
                            )
                        if acr in self.a2i:
                            ext[h_idx, self.a2i[acr]] += fv
                        elif self.strict_regions:
                            raise KeyError(f"Unknown region {acr!r} in sensory_inputs")
        else:
            for acr, val in sensory_inputs.items():
                fv = float(val)
                if not math.isfinite(fv):
                    raise ValueError(f"Non-finite sensory input {fv!r} for {acr}")
                if acr in self.a2i:
                    ext[:, self.a2i[acr]] += fv
                elif self.strict_regions:
                    raise KeyError(f"Unknown region {acr!r} in sensory_inputs")
        return ext

    def _compute_opto_arrays(
        self,
        perturbations: Sequence[OptogeneticPerturbation],
        t_sec: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not perturbations:
            return self._zero_opto, self._zero_opto, self._ones_silence
        opto_e = np.zeros((self.n_hemi, self.n_reg), dtype=np.float64)
        opto_i = np.zeros((self.n_hemi, self.n_reg), dtype=np.float64)
        silence_mask = np.ones((self.n_hemi, self.n_reg), dtype=np.float64)
        for p in perturbations:
            if not p.is_active_at(t_sec):
                continue
            if p.mode in ("sever_outgoing", "sever_incoming", "sever_edge"):
                continue
            if p.region not in self.a2i:
                if self.strict_regions:
                    raise KeyError(f"Unknown perturbation region {p.region!r}")
                continue
            idx = self.a2i[p.region]
            for h in self._hemis_for(p.hemisphere):
                if p.mode == "silence":
                    silence_mask[h, idx] = min(
                        silence_mask[h, idx], max(0.0, 1.0 - float(p.strength))
                    )
                    opto_i[h, idx] += 1.5 * float(p.strength)
                elif p.mode == "activate":
                    opto_e[h, idx] += 1.8 * float(p.strength)
                elif p.mode == "pv_activate":
                    opto_i[h, idx] += 2.2 * float(p.strength)
                elif p.mode == "pv_silence":
                    opto_i[h, idx] -= 1.5 * float(p.strength)
        return opto_e, opto_i, silence_mask

    def step(
        self,
        sensory_inputs: Optional[
            Union[Mapping[str, float], Mapping[str, Mapping[str, float]], np.ndarray]
        ] = None,
        *,
        state: Optional[MouseBrainState] = None,
        perturbations: Sequence[OptogeneticPerturbation] = (),
        efference_copy_cut: bool = False,
        obs_rates: Optional[np.ndarray] = None,
        obs_mask: Optional[np.ndarray] = None,
        assimilation_gain: float = 0.0,
        n_substeps: int = 1,
    ) -> Dict[str, Any]:
        """Advance whole-brain dynamics by ``n_substeps * dt_sec`` seconds."""
        if int(n_substeps) < 0:
            raise ValueError(f"n_substeps must be >= 0, got {n_substeps}")
        if (
            not math.isfinite(float(assimilation_gain))
            or float(assimilation_gain) < 0.0
        ):
            raise ValueError(
                f"assimilation_gain must be finite and >= 0, got {assimilation_gain}"
            )
        st = state if state is not None else MouseBrainState()
        ext = self._parse_sensory_inputs(sensory_inputs)

        if obs_rates is not None:
            obs_arr = np.asarray(obs_rates, dtype=np.float64)
            if not np.all(np.isfinite(obs_arr)):
                raise ValueError("obs_rates contains NaN or Inf")
        if obs_mask is not None:
            mask_arr = np.asarray(obs_mask, dtype=np.float64)
            if not np.all(np.isfinite(mask_arr)):
                raise ValueError("obs_mask contains NaN or Inf")
        if (
            self.dynamics == "spiking_lif"
            and float(assimilation_gain) > 0.0
            and obs_rates is not None
        ):
            raise NotImplementedError(
                "Observer rate assimilation (assimilation_gain > 0) is only supported in rate_ei mode"
            )

        steps_spikes = 0
        for _ in range(int(n_substeps)):
            opto_e, opto_i, silence_mask = self._compute_opto_arrays(
                perturbations, self.time_sec
            )
            ipsi_mask, contra_mask = self._compute_structural_masks(
                perturbations,
                efference_copy_cut=efference_copy_cut,
                t_sec=self.time_sec,
            )
            if self.dynamics == "rate_ei":
                self._substep_rate_ei(
                    ext,
                    opto_e,
                    opto_i,
                    silence_mask,
                    ipsi_mask,
                    contra_mask,
                    st,
                    obs_rates=obs_rates,
                    obs_mask=obs_mask,
                    assimilation_gain=float(assimilation_gain),
                )
            else:
                steps_spikes += self._substep_spiking(
                    ext,
                    opto_e,
                    opto_i,
                    silence_mask,
                    ipsi_mask,
                    contra_mask,
                    st,
                )
            self.time_sec += self.dt_sec

        self.total_spikes += steps_spikes
        out: Dict[str, Any] = {
            "time_sec": round(self.time_sec, 6),
            "left_e": {
                r.acronym: float(self.r_e[0, r.index]) for r in self.connectome.regions
            },
            "right_e": {
                r.acronym: float(self.r_e[1 if self.n_hemi == 2 else 0, r.index])
                for r in self.connectome.regions
            },
            "left_i": {
                r.acronym: float(self.r_i[0, r.index]) for r in self.connectome.regions
            },
            "rates_e": self.r_e.copy(),
            "rates_i": self.r_i.copy(),
            "spikes_this_step": int(steps_spikes),
            "total_spikes": int(self.total_spikes),
        }
        if self.plasticity_enabled and self.r_d1 is not None and self.r_d2 is not None:
            out["striatal_d1"] = self.r_d1.copy()
            out["striatal_d2"] = self.r_d2.copy()
        return out

    def _update_striatal_plasticity_step(
        self,
        dt: float,
        silence_mask: np.ndarray,
        ipsi_mask: np.ndarray,
        state: MouseBrainState,
    ) -> None:
        """Advance D1/D2 striatal MSN populations and three-factor eligibility traces."""
        if not self.plasticity_enabled or self.plasticity_config is None:
            return
        assert (
            self.W_ctx_d1 is not None
            and self.W_ctx_d2 is not None
            and self.r_d1 is not None
            and self.r_d2 is not None
            and self._elig_d1 is not None
            and self._elig_d2 is not None
            and self._elig_ctx_mos is not None
            and self._active_channel_mask is not None
        )
        cfg = self.plasticity_config
        eng = float(state.engagement)
        # Evoked cortical activity above resting baseline (MSN down-state threshold)
        u_ctx = np.maximum(0.0, self.r_e - self._tonic_base[None, :])
        if self._cp_idx is not None:
            cp_sil = silence_mask[:, self._cp_idx]
            cp_in_ok = ipsi_mask[:, self._cp_idx, :]
            u_in = u_ctx * cp_in_ok

            alpha_msn = min(1.0, dt / float(cfg.tau_msn_sec))
            drive_d1 = np.einsum("hcr,hr->hc", self.W_ctx_d1, u_in) * (
                0.25 + 0.75 * eng
            )
            target_d1 = (2.5 * np.tanh(np.maximum(0.0, drive_d1) / 2.5)) * cp_sil[
                :, None
            ]
            self.r_d1 += alpha_msn * (target_d1 - self.r_d1)

            if cfg.enable_d2_indirect:
                drive_d2 = np.einsum("hcr,hr->hc", self.W_ctx_d2, u_in) + float(
                    cfg.passive_d2_brake
                ) * (1.0 - eng)
                target_d2 = (2.5 * np.tanh(np.maximum(0.0, drive_d2) / 2.5)) * cp_sil[
                    :, None
                ]
                self.r_d2 += alpha_msn * (target_d2 - self.r_d2)
            else:
                self.r_d2.fill(0.0)
        else:
            u_in = np.zeros_like(u_ctx)
            self.r_d1.fill(0.0)
            self.r_d2.fill(0.0)

        # Biochemical CaMKII/PKA three-factor eligibility traces (tau ~ 0.30 s)
        decay_e = math.exp(-dt / float(cfg.tau_elig_sec))
        ch_gate = self._active_channel_mask
        pre_cp = u_in * self._ctx_cp_mask[None, :]
        post_d1 = (self.r_d1 + 0.15) * ch_gate
        post_d2 = (self.r_d2 + 0.15) * ch_gate
        self._elig_d1 = decay_e * self._elig_d1 + (1.0 - decay_e) * (
            post_d1[:, :, None] * pre_cp[:, None, :]
        )
        self._elig_d2 = decay_e * self._elig_d2 + (1.0 - decay_e) * (
            post_d2[:, :, None] * pre_cp[:, None, :]
        )
        if self._mos_idx is not None:
            mos_in_ok = ipsi_mask[:, self._mos_idx, :]
            pre_mos = u_ctx * mos_in_ok * self._ctx_mos_mask[None, :]
            post_mos = (
                np.maximum(
                    0.0,
                    self.r_e[:, self._mos_idx] - self._tonic_base[self._mos_idx],
                )
                + 0.10
            )
            self._elig_ctx_mos = decay_e * self._elig_ctx_mos + (1.0 - decay_e) * (
                post_mos[:, None] * pre_mos
            )

    def _eval_rate_rhs(
        self,
        r_e: np.ndarray,
        r_i: np.ndarray,
        delayed_e_by_bin: Mapping[int, np.ndarray],
        ext: np.ndarray,
        opto_e: np.ndarray,
        opto_i: np.ndarray,
        ipsi_mask: np.ndarray,
        contra_mask: np.ndarray,
        p: Dict[str, float],
        k_vec: np.ndarray,
        da_gain: float,
        silence_mask: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Exact nonlinear vector field whose linearization at (_tonic_base, _tonic_i_base) == build_ei_jacobian."""
        rmax = float(self.biophysics.rate_scale_r_max)
        lam = p["lam"]
        w_loc = p["w_loc"]
        w_gaba_loc = p["w_gaba_loc"]
        k_gaba = p["k_gaba_local"]
        g_long = p["g_long"] * da_gain
        g_gaba = p["g_gaba"]
        ff_r = p["ff_r"]
        gaba_i_r = p["gaba_to_i_ratio"]
        g_contra = float(self.biophysics.g_contra_ratio)

        # Smooth saturating deviations around tonic equilibrium with phi'(0) == 1.0 identically
        de_loc = rmax * np.tanh((r_e - self._tonic_base[None, :]) / rmax)
        di_loc = rmax * np.tanh((r_i - self._tonic_i_base[None, :]) / rmax)

        # Delayed long-range inputs using real per-edge CCFv3 _delay_steps bins!
        exc_long = np.zeros_like(r_e)
        inh_long = np.zeros_like(r_e)
        unmasked_ipsi = ipsi_mask is self._ones_mask
        for d_bin, r_del in delayed_e_by_bin.items():
            de_del = rmax * np.tanh((r_del - self._tonic_base[None, :]) / rmax)
            d_mask, A_glu_d, A_gaba_d = self._delay_slices[d_bin]
            if unmasked_ipsi:
                exc_long += de_del @ A_glu_d.T
                inh_long += de_del @ A_gaba_d.T
                if (
                    self.plasticity_enabled
                    and self.W_ctx_mos is not None
                    and self._mos_idx is not None
                ):
                    dm_mos = d_mask[self._mos_idx, :]
                    exc_long[:, self._mos_idx] += np.sum(
                        (self.W_ctx_mos * dm_mos[None, :]) * de_del, axis=1
                    )
            else:
                for h in range(self.n_hemi):
                    exc_long[h] += (A_glu_d * ipsi_mask[h]) @ de_del[h]
                    inh_long[h] += (A_gaba_d * ipsi_mask[h]) @ de_del[h]
                    if (
                        self.plasticity_enabled
                        and self.W_ctx_mos is not None
                        and self._mos_idx is not None
                    ):
                        w_mos_d = (
                            self.W_ctx_mos[h]
                            * d_mask[self._mos_idx, :]
                            * ipsi_mask[h, self._mos_idx, :]
                        )
                        exc_long[h, self._mos_idx] += float(w_mos_d @ de_del[h])

        # Contralateral callosal coupling (using delay bin 1 / max delay)
        if self.n_hemi == 2:
            r_c_del = (
                delayed_e_by_bin[self._unique_delays[-1]]
                if self._unique_delays
                else r_e
            )
            de_c = rmax * np.tanh((r_c_del - self._tonic_base[None, :]) / rmax)
            if contra_mask is self._ones_mask:
                de_c_swap = de_c[::-1]
                exc_long += g_contra * (de_c_swap @ self._A_contra_glu.T)
                inh_long += g_contra * (de_c_swap @ self._A_contra_gaba.T)
            else:
                for h in range(2):
                    oh = 1 - h
                    exc_long[h] += g_contra * (
                        (self._A_contra_glu * contra_mask[oh]) @ de_c[oh]
                    )
                    inh_long[h] += g_contra * (
                        (self._A_contra_gaba * contra_mask[oh]) @ de_c[oh]
                    )

        # Opt-in Dale-compliant D1/D2 striatal direct/indirect & nigral motor-gating loop
        if (
            self.plasticity_enabled
            and self.plasticity_config is not None
            and self.r_d1 is not None
            and self.r_d2 is not None
        ):
            cfg = self.plasticity_config
            a_gaba = self.connectome.A_gaba
            if self._cp_idx is not None:
                cp_sil = (
                    silence_mask[:, self._cp_idx]
                    if silence_mask is not None
                    else np.ones(self.n_hemi, dtype=np.float64)
                )
                d1_pop = np.mean(self.r_d1, axis=1) * cp_sil
                d2_pop = (
                    np.mean(self.r_d2, axis=1) * cp_sil
                    if cfg.enable_d2_indirect
                    else np.zeros(self.n_hemi, dtype=np.float64)
                )
                if (
                    self._snr_idx is not None
                    and float(a_gaba[self._snr_idx, self._cp_idx]) > 1e-6
                ):
                    # Direct pathway: GABAergic CP_D1 -| SNr (honoring ipsi_mask severing)
                    inh_long[:, self._snr_idx] += (
                        float(cfg.d1_snr_gain)
                        * ipsi_mask[:, self._snr_idx, self._cp_idx]
                        * d1_pop
                    )
                if (
                    self._gpe_idx is not None
                    and cfg.enable_d2_indirect
                    and float(a_gaba[self._gpe_idx, self._cp_idx]) > 1e-6
                ):
                    # Indirect pathway: GABAergic CP_D2 -| GPe -| SNr (honoring ipsi_mask severing)
                    inh_long[:, self._gpe_idx] += (
                        float(cfg.d2_gpe_gain)
                        * ipsi_mask[:, self._gpe_idx, self._cp_idx]
                        * d2_pop
                    )
            if (
                self._gpe_idx is not None
                and self._snr_idx is not None
                and cfg.enable_d2_indirect
                and float(cfg.gpe_snr_gain) > 0.0
                and float(a_gaba[self._snr_idx, self._gpe_idx]) > 1e-6
            ):
                gpe_to_snr_mask = ipsi_mask[:, self._snr_idx, self._gpe_idx]
                inh_long[:, self._snr_idx] += (
                    float(cfg.gpe_snr_gain) * gpe_to_snr_mask * de_loc[:, self._gpe_idx]
                )
            if self._snr_idx is not None and float(cfg.snr_motor_gate_gain) > 0.0:
                # Nigrotectal / nigrothalamic GABAergic motor gate: SNr -| SCm, MRN, TH, MD
                # (MD weighted by 0.55 matching Allen A_ipsi[MD, SNr]/A_ipsi[MRN, SNr] so CBGTC stays subcritical)
                de_snr = de_loc[:, self._snr_idx]
                gate_g = float(cfg.snr_motor_gate_gain)
                has_snr_midbrain = (
                    self._mrn_idx is not None
                    and float(a_gaba[self._mrn_idx, self._snr_idx]) > 1e-6
                )
                for m_idx, rel_w in (
                    (self._scm_idx, 1.0),
                    (self._mrn_idx, 1.0),
                    (self._th_idx, 0.85),
                    (self._md_idx, 0.55),
                ):
                    if m_idx is None:
                        continue
                    has_edge = float(a_gaba[m_idx, self._snr_idx]) > 1e-6 or (
                        m_idx == self._scm_idx and has_snr_midbrain
                    )
                    if has_edge:
                        inh_long[:, m_idx] += (
                            gate_g * rel_w * ipsi_mask[:, m_idx, self._snr_idx] * de_snr
                        )

        dr_e = (
            -lam * de_loc
            + (w_loc * self.d_glu - w_gaba_loc * self.d_gaba)[None, :] * de_loc
            - (k_vec * w_loc * self.d_glu + k_gaba * self.d_gaba)[None, :] * di_loc
            + g_long * exc_long
            - g_gaba * inh_long
            + lam * (ext + opto_e)
        )
        dr_i = (
            -lam * di_loc
            + (w_loc * self.d_glu)[None, :] * de_loc
            - (k_vec * w_loc * self.d_glu + k_gaba * self.d_gaba)[None, :] * di_loc
            + (ff_r * g_long) * exc_long
            - (gaba_i_r * g_gaba) * inh_long
            + lam * opto_i
        )
        return dr_e, dr_i

    def _substep_rate_ei(
        self,
        ext: np.ndarray,
        opto_e: np.ndarray,
        opto_i: np.ndarray,
        silence_mask: np.ndarray,
        ipsi_mask: np.ndarray,
        contra_mask: np.ndarray,
        state: MouseBrainState,
        *,
        obs_rates: Optional[np.ndarray],
        obs_mask: Optional[np.ndarray],
        assimilation_gain: float,
    ) -> None:
        dt = self.dt_sec
        p = self.biophysics.eval_state(state)
        k_vec = np.where(
            self.connectome.is_cortical,
            p["k_ei_base"] - p["k_ei_ctx_disinhib"],
            p["k_ei_base"],
        )
        da_gain = 1.0 + 0.12 * float(state.dopamine)

        buf_len = self._max_delay + 1
        delayed_by_bin = {
            d: self._history_e[(self._hist_ptr - d) % buf_len]
            for d in self._unique_delays
        }

        # Midpoint RK2 integration (stable across full [0,1]^2 plane for dt <= 5ms)
        dr_e1, dr_i1 = self._eval_rate_rhs(
            self.r_e,
            self.r_i,
            delayed_by_bin,
            ext,
            opto_e,
            opto_i,
            ipsi_mask,
            contra_mask,
            p,
            k_vec,
            da_gain,
            silence_mask=silence_mask,
        )
        re_mid = self.r_e + 0.5 * dt * dr_e1
        ri_mid = self.r_i + 0.5 * dt * dr_i1
        dr_e2, dr_i2 = self._eval_rate_rhs(
            re_mid,
            ri_mid,
            delayed_by_bin,
            ext,
            opto_e,
            opto_i,
            ipsi_mask,
            contra_mask,
            p,
            k_vec,
            da_gain,
            silence_mask=silence_mask,
        )

        # Two-component white + shared common-mode Wiener noise matching Stage 2 Q(eng, aro)
        if self.noise_std > 0.0:
            sq_dt = math.sqrt(dt)
            sg = p["sigma_global"]
            z_glo = float(self.rng.normal(0.0, 1.0))
            dw_e = (
                self.noise_std
                * sq_dt
                * (self.rng.normal(0.0, 1.0, size=self.r_e.shape) + sg * z_glo)
            )
            dw_i = (
                self.noise_std
                * sq_dt
                * (self.rng.normal(0.0, 1.0, size=self.r_i.shape) + 0.5 * sg * z_glo)
            )
        else:
            dw_e = 0.0
            dw_i = 0.0

        r_e_new = self.r_e + dt * dr_e2 + dw_e
        r_i_new = self.r_i + dt * dr_i2 + dw_i

        # Optional observer assimilation for recorded brain regions
        if obs_rates is not None and obs_mask is not None and assimilation_gain > 0.0:
            obs = np.asarray(obs_rates, dtype=np.float64)
            msk = np.asarray(obs_mask, dtype=np.float64)
            if obs.ndim == 1:
                obs = obs[None, :]
            if msk.ndim == 1:
                msk = msk[None, :]
            alpha = min(1.0, max(0.0, assimilation_gain))
            r_e_new = (1.0 - alpha * msk) * r_e_new + (alpha * msk) * obs

        r_e_new = np.clip(r_e_new, 0.0, 5.0) * silence_mask
        r_i_new = np.clip(r_i_new, 0.0, 5.0)
        self.r_e = r_e_new
        self.r_i = r_i_new

        self._hist_ptr = (self._hist_ptr + 1) % buf_len
        self._history_e[self._hist_ptr] = self.r_e
        if self.plasticity_enabled:
            self._update_striatal_plasticity_step(dt, silence_mask, ipsi_mask, state)

    def _substep_spiking(
        self,
        ext: np.ndarray,
        opto_e: np.ndarray,
        opto_i: np.ndarray,
        silence_mask: np.ndarray,
        ipsi_mask: np.ndarray,
        contra_mask: np.ndarray,
        state: MouseBrainState,
    ) -> int:
        assert self._v_mem is not None and self._i_syn is not None
        assert self._refrac is not None and self._W_spiking is not None
        assert self._rate_ema is not None and self._rate_ema_i is not None
        assert self._proj_mask_flat is not None

        dt = self.dt_sec
        eng = float(state.engagement)
        aro = float(state.arousal)
        npr = self.neurons_per_region
        n_e = self._n_e_per_reg
        n_i = self._n_i_per_reg

        # Membrane & synaptic time constants modulated by Engagement x Arousal
        tau_m = max(0.008, 0.024 - 0.011 * eng + 0.004 * aro)
        tau_s = 0.008
        refrac_steps = max(1, int(round(0.004 / dt)))

        # External + optogenetic currents per neuron (sil_flat silences ONLY projection neurons!)
        ext_flat = np.zeros(self._n_spiking, dtype=np.float32)
        opto_flat = np.zeros(self._n_spiking, dtype=np.float32)
        sil_flat = np.ones(self._n_spiking, dtype=np.float32)
        tonic_flat = np.zeros(self._n_spiking, dtype=np.float32)
        da_scale = 1.0 + 0.12 * float(state.dopamine)

        for h in range(self.n_hemi):
            for r in range(self.n_reg):
                base = (h * self.n_reg + r) * npr
                ext_flat[base : base + n_e] = float(ext[h, r]) * 1.05 * da_scale
                opto_flat[base : base + n_e] = float(opto_e[h, r]) * 0.80
                opto_flat[base + n_e : base + npr] = float(opto_i[h, r]) * 0.80
                sil_flat[base : base + n_e] = float(silence_mask[h, r])
                tonic_flat[base : base + n_e] = 0.78 + 0.14 * float(self._tonic_base[r])
                tonic_flat[base + n_e : base + npr] = 0.72

        if (
            self.plasticity_enabled
            and self.plasticity_config is not None
            and self.r_d1 is not None
            and self.r_d2 is not None
            and self.W_ctx_mos is not None
        ):
            cfg = self.plasticity_config
            a_gaba = self.connectome.A_gaba
            rmax = float(self.biophysics.rate_scale_r_max)
            u_ctx = np.maximum(0.0, self.r_e - self._tonic_base[None, :])
            has_snr_midbrain = (
                self._snr_idx is not None
                and self._mrn_idx is not None
                and float(a_gaba[self._mrn_idx, self._snr_idx]) > 1e-6
            )
            for h in range(self.n_hemi):
                if self._cp_idx is not None:
                    cp_sil_h = float(silence_mask[h, self._cp_idx])
                    d1_pop = float(np.mean(self.r_d1[h])) * cp_sil_h
                    d2_pop = (
                        float(np.mean(self.r_d2[h])) * cp_sil_h
                        if cfg.enable_d2_indirect
                        else 0.0
                    )
                    if (
                        self._snr_idx is not None
                        and float(a_gaba[self._snr_idx, self._cp_idx]) > 1e-6
                    ):
                        b_snr = (h * self.n_reg + self._snr_idx) * npr
                        ext_flat[b_snr : b_snr + n_e] -= (
                            float(cfg.d1_snr_gain)
                            * float(ipsi_mask[h, self._snr_idx, self._cp_idx])
                            * d1_pop
                            * 0.65
                        )
                    if (
                        self._gpe_idx is not None
                        and cfg.enable_d2_indirect
                        and float(a_gaba[self._gpe_idx, self._cp_idx]) > 1e-6
                    ):
                        b_gpe = (h * self.n_reg + self._gpe_idx) * npr
                        ext_flat[b_gpe : b_gpe + n_e] -= (
                            float(cfg.d2_gpe_gain)
                            * float(ipsi_mask[h, self._gpe_idx, self._cp_idx])
                            * d2_pop
                            * 0.65
                        )
                if (
                    self._snr_idx is not None
                    and self._gpe_idx is not None
                    and cfg.enable_d2_indirect
                    and float(cfg.gpe_snr_gain) > 0.0
                    and float(a_gaba[self._snr_idx, self._gpe_idx]) > 1e-6
                ):
                    b_snr = (h * self.n_reg + self._snr_idx) * npr
                    de_gpe = float(
                        rmax
                        * math.tanh(
                            (
                                float(self.r_e[h, self._gpe_idx])
                                - float(self._tonic_base[self._gpe_idx])
                            )
                            / rmax
                        )
                    )
                    ext_flat[b_snr : b_snr + n_e] -= (
                        float(cfg.gpe_snr_gain)
                        * float(ipsi_mask[h, self._snr_idx, self._gpe_idx])
                        * de_gpe
                        * 0.65
                    )
                if self._mos_idx is not None:
                    b_mos = (h * self.n_reg + self._mos_idx) * npr
                    mos_add = float(
                        (self.W_ctx_mos[h] * ipsi_mask[h, self._mos_idx, :]) @ u_ctx[h]
                    )
                    ext_flat[b_mos : b_mos + n_e] += mos_add * 0.90
                if self._snr_idx is not None and float(cfg.snr_motor_gate_gain) > 0.0:
                    de_snr = float(
                        rmax
                        * math.tanh(
                            (
                                float(self.r_e[h, self._snr_idx])
                                - float(self._tonic_base[self._snr_idx])
                            )
                            / rmax
                        )
                    )
                    for m_idx, rel_w in (
                        (self._scm_idx, 1.0),
                        (self._mrn_idx, 1.0),
                        (self._th_idx, 0.85),
                        (self._md_idx, 0.55),
                    ):
                        if m_idx is None:
                            continue
                        has_edge = float(a_gaba[m_idx, self._snr_idx]) > 1e-6 or (
                            m_idx == self._scm_idx and has_snr_midbrain
                        )
                        if has_edge:
                            b_m = (h * self.n_reg + m_idx) * npr
                            ext_flat[b_m : b_m + n_e] -= (
                                float(cfg.snr_motor_gate_gain)
                                * rel_w
                                * float(ipsi_mask[h, m_idx, self._snr_idx])
                                * de_snr
                                * 0.65
                            )

        # dt-invariant background + diffusion noise calibrated to physiological 8-15 Hz AI regime
        sigma_bg = (0.48 + 0.06 * aro) / math.sqrt(dt / 0.002)
        bg_curr = (
            tonic_flat
            + 0.05 * eng
            + 0.02 * aro
            + self.rng.normal(0.0, sigma_bg, size=self._n_spiking).astype(np.float32)
        )
        # Apply silencing cleanly to projection neurons without wiping opto_i on FS interneurons
        total_curr = (self._i_syn + ext_flat + bg_curr) * sil_flat + opto_flat

        decay_m = math.exp(-dt / tau_m)
        decay_s = math.exp(-dt / tau_s)
        active = self._refrac <= 0
        self._v_mem[active] = (
            decay_m * self._v_mem[active] + (1.0 - decay_m) * total_curr[active]
        )
        self._v_mem[~active] = 0.0
        self._refrac = np.maximum(0, self._refrac - 1)

        spiked = np.flatnonzero((self._v_mem >= 1.0) & active)
        self._i_syn *= decay_s
        if spiked.size > 0:
            self._v_mem[spiked] = 0.0
            self._refrac[spiked] = refrac_steps
            edge_mask = self._compute_spiking_edge_mask(ipsi_mask, contra_mask)
            self._W_spiking.propagate_spikes(spiked, self._i_syn, edge_mask=edge_mask)

        # Update population rate EMA (scaled to match rate_ei [0..3.5] operating range; 1.0 ~ 25 Hz)
        alpha_r = dt / 0.050
        spk_e = np.zeros((self.n_hemi, self.n_reg), dtype=np.float64)
        spk_i = np.zeros((self.n_hemi, self.n_reg), dtype=np.float64)
        for p_id in spiked:
            pid = int(p_id)
            h = pid // (self.n_reg * npr)
            rem = pid % (self.n_reg * npr)
            r = rem // npr
            u = rem % npr
            if u < n_e:
                spk_e[h, r] += 1.0 / (n_e * dt * 20.0)
            else:
                spk_i[h, r] += 1.0 / (n_i * dt * 20.0)

        self._rate_ema = (1.0 - alpha_r) * self._rate_ema + alpha_r * spk_e
        self._rate_ema_i = (1.0 - alpha_r) * self._rate_ema_i + alpha_r * spk_i
        # Copy (NEVER alias!) into self.r_e / self.r_i
        self.r_e[:] = self._rate_ema
        self.r_i[:] = self._rate_ema_i
        if self.plasticity_enabled:
            self._update_striatal_plasticity_step(dt, silence_mask, ipsi_mask, state)
        return int(spiked.size)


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
        out = np.zeros(Y_mat.shape[1], dtype=np.float64)
        for j in range(Y_mat.shape[1]):
            if np.std(yt[:, j]) > 1e-6 and np.std(pred[:, j]) > 1e-6:
                r = float(np.corrcoef(yt[:, j], pred[:, j])[0, 1])
                out[j] = max(0.0, r) ** 2
        return out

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
            elif task_norm == "social_dyad" and n_mice >= 2:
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
