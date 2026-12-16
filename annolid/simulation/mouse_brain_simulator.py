"""Whole-Brain Mouse Connectome Dynamics Simulator (``rate_ei`` & ``spiking_lif``).

Provides :class:`MouseWholeBrainSimulator`, built on top of the pure-NumPy
connectome and biophysics primitives in
:mod:`annolid.simulation.mouse_brain_connectome`.
"""

from __future__ import annotations

import math
from typing import (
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

from annolid.simulation.mouse_brain_connectome import (
    DEFAULT_BIOPHYSICS,
    MOTOR_BROADCAST_SOURCES,
    SENSORY_RECEPTOR_TARGETS,
    DaleStriatalPlasticityConfig,
    MouseBrainBiophysicsConfig,
    MouseBrainState,
    MouseConnectome,
    OptogeneticPerturbation,
    SparseSynapticWeights,
    audit_ei_jacobian_dale_violations,
    build_canonical_mouse_connectome,
)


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


__all__ = ["MouseWholeBrainSimulator"]
