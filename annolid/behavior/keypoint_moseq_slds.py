"""Gap-aware Sticky AR-HMM and Student-t SLDS numerical kernels for Keypoint-MoSeq.

Keeps core linear-algebra and probabilistic inference routines isolated from high-level
project/data structures:
- Contiguous frame-gap segmentation (prevents temporal bleeding across missing frames)
- Cholesky / ridge-regularized SPD matrix inversion (safe on constant / rank-deficient poses)
- Scaled log-space Forward-Backward and Viterbi decoding per contiguous segment
- Regularized ridge/NIW VAR(L) and Sticky HDP-HMM M-steps
- Information-form Kalman Filter + Rauch-Tung-Striebel (RTS) smoother per segment
"""

from __future__ import annotations

import math
from typing import List, Mapping, Sequence, Tuple

import numpy as np

__all__ = [
    "ar_log_emissions",
    "build_lag_matrix_segmented",
    "forward_backward_segmented",
    "kalman_rts_smooth_pose_segmented",
    "kmeans_pp_init",
    "m_step_ar_parameters",
    "m_step_sticky_hdp_transitions",
    "median_bout_duration_frames",
    "safe_spd_inv",
    "split_contiguous_segments",
    "viterbi_decode_segmented",
]


def split_contiguous_segments(
    frames: np.ndarray, *, max_gap: int = 2
) -> List[Tuple[int, int]]:
    """Split frame timeline into contiguous half-open slices ``[(lo, hi), ...]``."""
    arr = np.asarray(frames, dtype=np.int64).ravel()
    n = int(arr.size)
    if n == 0:
        return []
    if n == 1:
        return [(0, 1)]
    gap_lim = max(1, int(max_gap))
    segs: List[Tuple[int, int]] = []
    start = 0
    for i in range(1, n):
        diff = int(arr[i] - arr[i - 1])
        if diff > gap_lim or diff <= 0:
            segs.append((start, i))
            start = i
    segs.append((start, n))
    return segs


def safe_spd_inv(mat: np.ndarray) -> np.ndarray:
    """Invert a symmetric positive-(semi)definite matrix with adaptive jitter + pinv fallback."""
    sym = 0.5 * (mat + mat.T)
    d = sym.shape[0]
    eye_d = np.eye(d, dtype=np.float64)
    jitter = 1e-7
    for _ in range(6):
        try:
            chol = np.linalg.cholesky(sym + jitter * eye_d)
            inv_l = np.linalg.solve(chol, eye_d)
            inv = inv_l.T @ inv_l
            return 0.5 * (inv + inv.T)
        except np.linalg.LinAlgError:
            jitter *= 10.0
    inv = np.linalg.pinv(sym, rcond=1e-9)
    return 0.5 * (inv + inv.T)


def build_lag_matrix_segmented(
    x: np.ndarray,
    frames: np.ndarray,
    nlags: int,
    *,
    max_gap: int = 2,
) -> np.ndarray:
    """Build ``(T, nlags * d + 1)`` lagged design matrix clamped within each contiguous segment."""
    t_len, d = x.shape
    out = np.empty((t_len, nlags * d + 1), dtype=np.float64)
    out[:, -1] = 1.0
    for lo, hi in split_contiguous_segments(frames, max_gap=max_gap):
        seg_len = hi - lo
        seg_x = x[lo:hi]
        idx_base = np.arange(seg_len)
        for lag in range(1, nlags + 1):
            src = np.clip(idx_base - lag, 0, seg_len - 1)
            out[lo:hi, (lag - 1) * d : lag * d] = seg_x[src]
    return out


def kmeans_pp_init(
    X: np.ndarray, k: int, *, seed: int = 42, max_iter: int = 25
) -> np.ndarray:
    """Deterministic K-Means++ initialization with subsampling for long sequences."""
    rng = np.random.default_rng(int(seed))
    n = X.shape[0]
    k_eff = max(1, min(int(k), n))
    if n > 6000:
        sub_idx = rng.choice(n, size=6000, replace=False)
        X_sub = X[sub_idx]
    else:
        X_sub = X
    m = X_sub.shape[0]
    centers = np.empty((k_eff, X.shape[1]), dtype=np.float64)
    centers[0] = X_sub[int(rng.integers(0, m))]
    min_d2 = np.sum((X_sub - centers[0]) ** 2, axis=1)
    for c in range(1, k_eff):
        total = float(np.sum(min_d2))
        if total <= 1e-12:
            centers[c] = X_sub[int(rng.integers(0, m))]
        else:
            probs = min_d2 / total
            centers[c] = X_sub[int(rng.choice(m, p=probs))]
        d2_new = np.sum((X_sub - centers[c]) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, d2_new)

    labels_sub = np.zeros(m, dtype=np.int64)
    for _ in range(max_iter):
        d2 = (
            np.sum(X_sub * X_sub, axis=1, keepdims=True)
            + np.sum(centers * centers, axis=1)[None, :]
            - 2.0 * (X_sub @ centers.T)
        )
        new_lbl = np.argmin(d2, axis=1)
        if np.array_equal(new_lbl, labels_sub):
            break
        labels_sub = new_lbl
        for c in range(k_eff):
            members = X_sub[labels_sub == c]
            if members.shape[0] > 0:
                centers[c] = np.mean(members, axis=0)

    d2_full = (
        np.sum(X * X, axis=1, keepdims=True)
        + np.sum(centers * centers, axis=1)[None, :]
        - 2.0 * (X @ centers.T)
    )
    return np.argmin(d2_full, axis=1).astype(np.int64)


def ar_log_emissions(
    x: np.ndarray,
    phi: np.ndarray,
    ar_weights: np.ndarray,
    ar_covs: np.ndarray,
) -> np.ndarray:
    """Compute ``(T, K)`` Gaussian log-likelihoods for VAR(L) emissions."""
    t_len, d = x.shape
    k_states = ar_weights.shape[0]
    log_lik = np.empty((t_len, k_states), dtype=np.float64)
    const_term = d * math.log(2.0 * math.pi)
    eye_d = np.eye(d, dtype=np.float64)

    for k in range(k_states):
        pred = phi @ ar_weights[k]
        resid = x - pred
        cov = 0.5 * (ar_covs[k] + ar_covs[k].T)
        jitter = 1e-6
        for _ in range(5):
            try:
                chol = np.linalg.cholesky(cov + jitter * eye_d)
                break
            except np.linalg.LinAlgError:
                jitter *= 10.0
        else:
            diag_v = np.maximum(1e-4, np.diag(cov))
            chol = np.diag(np.sqrt(diag_v))
        log_det = 2.0 * float(np.sum(np.log(np.maximum(1e-12, np.diag(chol)))))
        whitened = np.linalg.solve(chol, resid.T)
        quad = np.sum(whitened * whitened, axis=0)
        log_lik[:, k] = -0.5 * (const_term + log_det + quad)

    return log_lik


def _forward_backward_single(
    log_emit: np.ndarray,
    init_probs: np.ndarray,
    trans_probs: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, float]:
    t_len, k_states = log_emit.shape
    frame_max = np.max(log_emit, axis=1, keepdims=True)
    emit = np.exp(np.clip(log_emit - frame_max, -700.0, 0.0))

    alpha = np.empty((t_len, k_states), dtype=np.float64)
    scales = np.empty((t_len,), dtype=np.float64)

    a0 = init_probs * emit[0]
    s0 = float(np.sum(a0))
    if s0 <= 1e-300:
        a0 = np.full((k_states,), 1.0 / float(k_states), dtype=np.float64)
        s0 = 1.0
    alpha[0] = a0 / s0
    scales[0] = s0

    for t in range(1, t_len):
        at = (alpha[t - 1] @ trans_probs) * emit[t]
        st = float(np.sum(at))
        if st <= 1e-300:
            at = np.full((k_states,), 1.0 / float(k_states), dtype=np.float64)
            st = 1.0
        alpha[t] = at / st
        scales[t] = st

    beta = np.ones((t_len, k_states), dtype=np.float64)
    for t in range(t_len - 2, -1, -1):
        bt = trans_probs @ (emit[t + 1] * beta[t + 1])
        sb = float(np.sum(bt))
        if sb > 1e-300:
            beta[t] = bt / sb
        else:
            beta[t] = 1.0 / float(k_states)

    gamma = alpha * beta
    g_sum = np.sum(gamma, axis=1, keepdims=True)
    gamma = np.where(
        g_sum > 1e-300, gamma / np.maximum(1e-300, g_sum), 1.0 / float(k_states)
    )

    if t_len > 1:
        weighted_next = emit[1:] * beta[1:]
        next_proj = weighted_next @ trans_probs.T
        step_norm = np.sum(alpha[:-1] * next_proj, axis=1, keepdims=True)
        alpha_normed = alpha[:-1] / np.maximum(1e-300, step_norm)
        xi_sum = trans_probs * (alpha_normed.T @ weighted_next)
    else:
        xi_sum = np.zeros((k_states, k_states), dtype=np.float64)

    log_lik = float(
        np.sum(frame_max[:, 0]) + np.sum(np.log(np.maximum(1e-300, scales)))
    )
    return gamma, xi_sum, log_lik


def forward_backward_segmented(
    log_emit: np.ndarray,
    frames: np.ndarray,
    init_probs: np.ndarray,
    trans_probs: np.ndarray,
    *,
    max_gap: int = 2,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Run exact scaled Forward-Backward independently across contiguous frame segments.

    Returns ``(gamma (T, K), xi_sum (K, K), init_gamma_sum (K,), total_log_lik)``.
    """
    t_len, k_states = log_emit.shape
    gamma = np.empty((t_len, k_states), dtype=np.float64)
    xi_total = np.zeros((k_states, k_states), dtype=np.float64)
    init_total = np.zeros((k_states,), dtype=np.float64)
    total_ll = 0.0

    for lo, hi in split_contiguous_segments(frames, max_gap=max_gap):
        g_seg, xi_seg, ll_seg = _forward_backward_single(
            log_emit[lo:hi], init_probs, trans_probs
        )
        gamma[lo:hi] = g_seg
        xi_total += xi_seg
        init_total += g_seg[0]
        total_ll += ll_seg
    return gamma, xi_total, init_total, total_ll


def _viterbi_single(
    log_emit: np.ndarray,
    log_init: np.ndarray,
    log_trans: np.ndarray,
) -> np.ndarray:
    t_len, k_states = log_emit.shape
    dp = np.empty((t_len, k_states), dtype=np.float64)
    back = np.zeros((t_len, k_states), dtype=np.int64)
    dp[0] = log_init + log_emit[0]

    for t in range(1, t_len):
        scores = dp[t - 1][:, None] + log_trans
        best_prev = np.argmax(scores, axis=0)
        back[t] = best_prev
        dp[t] = scores[best_prev, np.arange(k_states)] + log_emit[t]

    states = np.empty((t_len,), dtype=np.int64)
    states[-1] = int(np.argmax(dp[-1]))
    for t in range(t_len - 2, -1, -1):
        states[t] = back[t + 1, states[t + 1]]
    return states


def viterbi_decode_segmented(
    log_emit: np.ndarray,
    frames: np.ndarray,
    init_probs: np.ndarray,
    trans_probs: np.ndarray,
    *,
    max_gap: int = 2,
) -> np.ndarray:
    """Run exact log-space Viterbi decoding independently across contiguous frame segments."""
    t_len = log_emit.shape[0]
    log_init = np.log(np.maximum(1e-300, init_probs))
    log_trans = np.log(np.maximum(1e-300, trans_probs))
    states = np.empty((t_len,), dtype=np.int64)
    for lo, hi in split_contiguous_segments(frames, max_gap=max_gap):
        states[lo:hi] = _viterbi_single(log_emit[lo:hi], log_init, log_trans)
    return states


def median_bout_duration_frames(
    seq_map: Mapping[str, np.ndarray],
    frames_map: Mapping[str, np.ndarray] | None = None,
    *,
    max_gap: int = 2,
) -> float:
    """Compute median contiguous syllable bout length (frames), splitting across frame gaps."""
    durations: List[int] = []
    gap_lim = max(1, int(max_gap))
    for name, seq in seq_map.items():
        if seq.size == 0:
            continue
        f_arr = frames_map.get(name) if frames_map is not None else None
        start = 0
        for i in range(1, seq.size + 1):
            gap_break = (
                f_arr is not None
                and i < seq.size
                and int(f_arr[i] - f_arr[i - 1]) > gap_lim
            )
            if i == seq.size or seq[i] != seq[start] or gap_break:
                durations.append(i - start)
                start = i
    return float(np.median(durations)) if durations else 0.0


def m_step_ar_parameters(
    xs: Sequence[np.ndarray],
    phis: Sequence[np.ndarray],
    gammas: Sequence[np.ndarray],
    *,
    prior_cov: np.ndarray,
    s0_scale: float,
    k0_scale: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Regularized ridge/NIW M-step for state-specific VAR(L) weights and covariances."""
    d = xs[0].shape[1]
    p_dim = phis[0].shape[1]
    k_states = gammas[0].shape[1]

    ar_weights = np.zeros((k_states, p_dim, d), dtype=np.float64)
    ar_covs = np.empty((k_states, d, d), dtype=np.float64)

    w_prior = np.zeros((p_dim, d), dtype=np.float64)
    w_prior[:d, :d] = 0.7 * np.eye(d, dtype=np.float64)
    ridge_scale = max(1e-3, 1.0 / max(1e-3, float(k0_scale)))
    prior_prec = ridge_scale * np.eye(p_dim, dtype=np.float64)
    prior_prec[-1, -1] *= 0.25

    prior_dof = float(d + 2)
    prior_scatter = max(1e-4, float(s0_scale)) * prior_dof * prior_cov
    min_diag = 1e-4 * np.maximum(1.0, np.diag(prior_cov))

    all_x = np.concatenate(xs, axis=0)
    all_phi = np.concatenate(phis, axis=0)
    all_g = np.concatenate(gammas, axis=0)

    for k in range(k_states):
        gk = all_g[:, k]
        nk = float(np.sum(gk))
        if nk < 2.0:
            ar_weights[k] = w_prior
            ar_covs[k] = prior_cov.copy()
            continue

        sqrt_g = np.sqrt(gk)[:, None]
        phi_w = all_phi * sqrt_g
        x_w = all_x * sqrt_g

        lhs = phi_w.T @ phi_w + prior_prec
        rhs = phi_w.T @ x_w + prior_prec @ w_prior
        try:
            wk = np.linalg.solve(lhs, rhs)
        except np.linalg.LinAlgError:
            wk = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
        ar_weights[k] = wk

        resid = all_x - (all_phi @ wk)
        rw = resid * sqrt_g
        scatter = rw.T @ rw + prior_scatter
        cov = scatter / (nk + prior_dof)
        cov = 0.5 * (cov + cov.T)
        cov[np.diag_indices(d)] = np.maximum(np.diag(cov), min_diag)
        ar_covs[k] = cov

    return ar_weights, ar_covs


def m_step_sticky_hdp_transitions(
    gammas: Sequence[np.ndarray],
    xi_sums: Sequence[np.ndarray],
    init_gamma_sums: Sequence[np.ndarray],
    *,
    alpha: float,
    gamma_conc: float,
    kappa: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sticky HDP-HMM MAP M-step updating ``(init_probs, trans_probs, beta_weights)``."""
    k_states = gammas[0].shape[1]
    total_xi = np.sum(xi_sums, axis=0)
    init_counts = np.sum(init_gamma_sums, axis=0)
    occ_counts = np.sum([np.sum(g, axis=0) for g in gammas], axis=0)

    beta_num = occ_counts + (float(gamma_conc) / float(k_states)) * 1e-2
    beta = np.maximum(1e-6, beta_num / max(1e-12, float(np.sum(beta_num))))
    beta = beta / float(np.sum(beta))

    init_num = init_counts + float(alpha) * beta + 1e-6
    init_probs = init_num / float(np.sum(init_num))

    prior_mat = float(alpha) * beta[None, :] + float(kappa) * np.eye(
        k_states, dtype=np.float64
    )
    trans_num = total_xi + prior_mat + 1e-9
    trans_probs = trans_num / np.sum(trans_num, axis=1, keepdims=True)
    return init_probs, trans_probs, beta


def _kalman_rts_smooth_single(
    y_centered: np.ndarray,
    obs_precision_flat: np.ndarray,
    states: np.ndarray,
    pca_basis: np.ndarray,
    a1_all: np.ndarray,
    ar_weights_pose: np.ndarray,
    q_all: np.ndarray,
    x_prev: np.ndarray,
    nlags: int,
) -> np.ndarray:
    t_len, d = x_prev.shape
    eye_d = np.eye(d, dtype=np.float64)
    c_t = pca_basis.T
    c_lam_y = (obs_precision_flat * y_centered) @ pca_basis

    offsets = np.empty((t_len, d), dtype=np.float64)
    for t in range(t_len):
        k = int(states[t])
        off = ar_weights_pose[k, -1, :].copy()
        for lag in range(2, nlags + 1):
            src_t = max(0, t - lag)
            a_l = ar_weights_pose[k, (lag - 1) * d : lag * d, :]
            off += x_prev[src_t] @ a_l
        offsets[t] = off

    m_filt = np.empty((t_len, d), dtype=np.float64)
    v_filt = np.empty((t_len, d, d), dtype=np.float64)
    m_pred = np.empty((t_len, d), dtype=np.float64)
    v_pred = np.empty((t_len, d, d), dtype=np.float64)

    for t in range(t_len):
        lam_t = obs_precision_flat[t]
        h_t = (c_t * lam_t[None, :]) @ pca_basis
        g_t = c_lam_y[t]

        if t == 0:
            mp = x_prev[0].copy()
            vp = q_all[int(states[0])] * 4.0 + 1e-3 * eye_d
        else:
            k = int(states[t])
            ak = a1_all[k]
            mp = ak @ m_filt[t - 1] + offsets[t]
            vp = ak @ v_filt[t - 1] @ ak.T + q_all[k]
            vp = 0.5 * (vp + vp.T) + 1e-5 * eye_d

        m_pred[t] = mp
        v_pred[t] = vp

        vp_inv = safe_spd_inv(vp)
        vf = safe_spd_inv(vp_inv + h_t + 1e-6 * eye_d)
        m_filt[t] = vf @ (vp_inv @ mp + g_t)
        v_filt[t] = vf

    m_smooth = np.empty((t_len, d), dtype=np.float64)
    m_smooth[-1] = m_filt[-1]
    for t in range(t_len - 2, -1, -1):
        k_next = int(states[t + 1])
        ak_next = a1_all[k_next]
        gain = v_filt[t] @ ak_next.T @ safe_spd_inv(v_pred[t + 1])
        m_smooth[t] = m_filt[t] + gain @ (m_smooth[t + 1] - m_pred[t + 1])

    return m_smooth


def kalman_rts_smooth_pose_segmented(
    ego_flat: np.ndarray,
    obs_precision_flat: np.ndarray,
    states: np.ndarray,
    frames: np.ndarray,
    pca_mean: np.ndarray,
    pca_basis: np.ndarray,
    ar_weights_pose: np.ndarray,
    ar_covs_pose: np.ndarray,
    x_prev: np.ndarray,
    nlags: int,
    *,
    max_gap: int = 2,
) -> np.ndarray:
    """Information-form Kalman/RTS smoother split cleanly across non-contiguous frame gaps."""
    t_len, d = x_prev.shape
    y_centered = ego_flat - pca_mean[None, :]
    a1_all = ar_weights_pose[:, :d, :].transpose(0, 2, 1)
    out = np.empty((t_len, d), dtype=np.float64)

    for lo, hi in split_contiguous_segments(frames, max_gap=max_gap):
        out[lo:hi] = _kalman_rts_smooth_single(
            y_centered=y_centered[lo:hi],
            obs_precision_flat=obs_precision_flat[lo:hi],
            states=states[lo:hi],
            pca_basis=pca_basis,
            a1_all=a1_all,
            ar_weights_pose=ar_weights_pose,
            q_all=ar_covs_pose,
            x_prev=x_prev[lo:hi],
            nlags=nlags,
        )
    return out
