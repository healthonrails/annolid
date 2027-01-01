"""Allen Mouse Brain Mesoscale Connectome, Biophysics Configs & Spectral Diagnostics.

Pure-NumPy data structures, asset loading, Dale-law Jacobian auditing, null-model
rewiring, and sparse CSR synaptic operators shared by
:mod:`annolid.simulation.mouse_brain_simulator` and
:mod:`annolid.simulation.mouse_brain_embodied`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from importlib import resources as importlib_resources
import json
import math
from pathlib import Path
import sys
from typing import (
    Any,
    Dict,
    List,
    Optional,
    Tuple,
    Union,
)

import numpy as np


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
    if n_grid > 1 and t_max_sec > 0.0:
        dt_step = float(ts[1] - ts[0])
        E_step = _pure_numpy_expm_pade(J * dt_step)
        E = np.eye(J.shape[0], dtype=np.float64)
        for idx in range(1, n_grid):
            E = E @ E_step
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
    if hurwitz_stable:
        svals = np.linalg.svd(J, compute_uv=False)
        min_sv = float(svals[-1]) if svals.size > 0 else 0.0
        resolvent_gain = (1.0 / min_sv) if min_sv > 1e-15 else float("inf")
    else:
        resolvent_gain = float("inf")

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
        starts = self.indptr[spike_indices]
        ends = self.indptr[spike_indices + 1]
        lengths = ends - starts
        total = int(np.sum(lengths))
        if total <= 0:
            return
        nonzero = lengths > 0
        starts = starts[nonzero]
        lengths = lengths[nonzero]
        # Vectorized CSR slice expansion + bincount accumulation.
        base_offsets = np.repeat(starts, lengths)
        group_starts = np.repeat(np.cumsum(lengths) - lengths, lengths)
        edge_pos = base_offsets + (np.arange(total, dtype=np.int64) - group_starts)
        dst = self.indices[edge_pos]
        w = self.data[edge_pos]
        if edge_mask is not None:
            w = w * edge_mask[edge_pos]
        out_current += np.bincount(
            dst, weights=w, minlength=out_current.shape[0]
        ).astype(out_current.dtype, copy=False)


__all__ = [
    "CORTICAL_DIVISIONS",
    "DEFAULT_BIOPHYSICS",
    "DEFAULT_CONNECTOME_FILENAME",
    "MOTOR_BROADCAST_SOURCES",
    "MOUSE_CONNECTOME_METADATA",
    "MOUSE_PATHWAY_GROUPS",
    "SENSORY_PERIPHERAL_SOMATO",
    "SENSORY_PERIPHERAL_VISUAL",
    "SENSORY_RECEPTOR_TARGETS",
    "SUPPORTED_HEMISPHERES",
    "SUPPORTED_MOUSE_BRAIN_DYNAMICS",
    "SUPPORTED_MOUSE_BRAIN_SCALES",
    "SUPPORTED_NULL_MODELS",
    "SUPPORTED_PERTURBATION_MODES",
    "SYLLABLE_BEHAVIOR_NAMES",
    "DaleStriatalPlasticityConfig",
    "MouseBrainBiophysicsConfig",
    "MouseBrainRegion",
    "MouseBrainState",
    "MouseConnectome",
    "OptogeneticPerturbation",
    "SparseSynapticWeights",
    "audit_ei_jacobian_dale_violations",
    "build_canonical_mouse_connectome",
    "compute_connectome_spectral_diagnostics",
    "default_mouse_connectome_asset_path",
]
