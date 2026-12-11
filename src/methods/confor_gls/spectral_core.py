"""RMT spiked-covariance Gavish-Donoho shrinkage, robust Q-residual subspace, and DIVI+ gating."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
from sklearn.decomposition import TruncatedSVD


@dataclass
class SpectralSummary:
    """RMT-denoised spectral representation, robust Q-residuals, and DIVI+ feature priors."""

    X_proc: np.ndarray
    X_rank: np.ndarray
    Z_sig: np.ndarray         # Gavish-Donoho shrunk signal coords (n, r_sig)
    Z_unshrunk: np.ndarray    # Exact unshrunk U_r * Sigma_r (n, r_sig)
    U_white: np.ndarray       # Whitened orthogonal basis U_r (n, r_sig)
    sigma_full: np.ndarray    # Full singular values (min(n-1, p),)
    sigma_shrunk: np.ndarray  # Shrunk singular values (r_sig,)
    r_sig: int
    sigma_noise_hat: float
    q_residual_raw: np.ndarray    # Exact Jackson-Mudholkar Q = ||x_c - P_r x_c||^2 (n,)
    q_residual_rob: np.ndarray    # Robust winsorized-subspace Q-residual (defeats leverage masking)
    t2_hotelling: np.ndarray      # In-subspace Hotelling T^2 (n,)
    s_prior: np.ndarray           # Dual-metric DIVI+ feature prior (p,)
    s_knn_prior: np.ndarray       # Self-tuning local-scale feature affinity (n, n)


def _gavish_donoho_omega(beta: float) -> float:
    """Compute the Gavish-Donoho (2014) optimal hard-thresholding coefficient for aspect ratio beta."""
    return float(0.56 * beta**3 - 0.95 * beta**2 + 1.82 * beta + 1.43)


def _exact_thin_svd(X_c: np.ndarray, max_rank: int | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Compute exact thin SVD via isometric Gram eigendecomposition when p > 2n & n <= 1200."""
    n, p = X_c.shape
    rmax = min(n - 1, p) if max_rank is None else min(max_rank, n - 1, p)
    rmax = max(1, rmax)
    if n <= 1200 and p > 2 * n:
        # Isometric Gram eigendecomposition avoids O(n * p^2) SVD cost in high-dimensional p >> n regimes
        gram = X_c @ X_c.T
        gram = 0.5 * (gram + gram.T)
        evals, evecs = eigh(gram)
        evals = np.maximum(evals[::-1][:rmax], 0.0)
        U = evecs[:, ::-1][:, :rmax]
        s = np.sqrt(evals)
        return np.ascontiguousarray(U, dtype=np.float64), np.ascontiguousarray(s, dtype=np.float64), None
    if min(n, p) <= 600:
        U, s, Vt = np.linalg.svd(X_c, full_matrices=False)
        return U[:, :rmax], s[:rmax], Vt[:rmax]
    svd = TruncatedSVD(n_components=rmax, random_state=42)
    scores = svd.fit_transform(X_c)
    s = svd.singular_values_
    U = np.divide(scores, np.maximum(s[None, :], 1e-12))
    return U, s, svd.components_


def _column_pct_rank(vals: np.ndarray) -> np.ndarray:
    """Map feature scores to normalized percentile ranks in [0, 1]."""
    p = vals.size
    if p <= 1:
        return np.ones_like(vals, dtype=np.float64) * 0.5
    ranks = rankdata(vals, method="average")
    return (ranks - 1.0) / float(p - 1)


def _sym_knn_laplacian_smoothness(Z_emb: np.ndarray, X_cols: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Corrected [0, 2] normalized Laplacian smoothness + self-tuning Zelnik-Manor affinity."""
    n, _ = X_cols.shape
    k_nn = min(n - 1, max(3, min(15, int(np.floor(np.sqrt(n))))))
    dists = cdist(Z_emb, Z_emb, metric="euclidean")
    np.fill_diagonal(dists, np.inf)

    # Local kth-neighbor scale sigma_i for self-tuning affinity (Zelnik-Manor 2004)
    sorted_d = np.sort(dists, axis=1)
    k_loc = min(n - 2, max(2, min(7, k_nn)))
    sigma_loc = np.maximum(sorted_d[:, k_loc], 1e-8)

    order = np.argsort(dists, axis=1)
    W = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        nbrs = order[i, :k_nn]
        W[i, nbrs] = np.exp(-(dists[i, nbrs] ** 2) / (sigma_loc[i] * sigma_loc[nbrs]))
    W = np.maximum(W, W.T)
    np.fill_diagonal(W, 0.0)

    deg = np.sum(W, axis=1)
    inv_sqrt = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    P_sym = W * (inv_sqrt[:, None] * inv_sqrt[None, :])

    # Column-wise Rayleigh quotient: 1 - 0.5 * (x_tilde^T L x_tilde) = 0.5 * (1 + x_tilde^T P_sym x_tilde)
    col_norms = np.maximum(np.linalg.norm(X_cols, axis=0), 1e-12)
    X_tilde = X_cols / col_norms[None, :]
    # Fast trace per column: sum(X_tilde * (P_sym @ X_tilde), axis=0)
    PX = P_sym @ X_tilde
    rq = np.sum(X_tilde * PX, axis=0)
    ell = np.clip(0.5 * (1.0 + rq), 0.0, 1.0)

    # Full self-tuning affinity matrix for low-support consensus prior
    S_st = np.exp(-(dists**2) / np.maximum(sigma_loc[:, None] * sigma_loc[None, :], 1e-12))
    np.fill_diagonal(S_st, 1.0)
    return ell, S_st


def compute_spectral_and_divi_summary(
    X_proc: np.ndarray,
    *,
    max_sig_rank: int = 48,
) -> SpectralSummary:
    """Compute Gavish-Donoho denoised subspace, Jackson-Mudholkar Q, Hotelling T^2, and DIVI+ prior."""
    X = np.asarray(X_proc, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] < 3 or X.shape[1] < 1:
        raise ValueError(f"Expected 2D X_proc with n>=3, p>=1; got shape {X.shape}.")
    if not np.all(np.isfinite(X)):
        raise ValueError("X_proc must contain only finite values (no NaN or Inf).")
    n, p = X.shape
    X_c = X - np.mean(X, axis=0, keepdims=True)

    U_full, s_full, _ = _exact_thin_svd(X_c)
    rmax = s_full.size
    beta = min(n, p) / float(max(n, p))

    # Estimate Marchenko-Pastur bulk noise scale from median singular value and apply Gavish-Donoho threshold
    s_med = float(np.median(s_full)) if rmax >= 3 else float(np.min(s_full))
    # Approximate MP median scale
    omega = _gavish_donoho_omega(beta)
    tau_gd = max(omega * s_med, 1e-10)
    sigma_noise = max(s_med / max(1e-6, np.sqrt(max(n, p)) * (1.0 - 0.4 * beta)), 1e-8)

    above = int(np.sum(s_full > tau_gd))
    r_sig = max(2, min(max_sig_rank, max(above, min(rmax, max(2, int(np.floor(np.sqrt(n))))))))
    r_sig = min(r_sig, rmax)

    # Gavish-Donoho optimal Frobenius shrinker mapped onto scaled singular values;
    # normalize threshold edge at tau_gd -> y_edge = 1 + sqrt(beta) (Marchenko-Pastur upper edge)
    scale_factor = tau_gd / (1.0 + np.sqrt(beta))
    y_vals = s_full[:r_sig] / max(scale_factor, 1e-12)
    s_shrunk = np.empty(r_sig, dtype=np.float64)
    for k in range(r_sig):
        yk = float(y_vals[k])
        if yk > 1.0 + np.sqrt(beta) + 1e-6:
            disc = max(0.0, (yk**2 - beta - 1.0) ** 2 - 4.0 * beta)
            s_shrunk[k] = scale_factor * (np.sqrt(disc) / yk)
        else:
            # Smooth soft tail floor instead of total zeroing to preserve secondary weak signals
            s_shrunk[k] = 0.25 * float(s_full[k])

    U_r = U_full[:, :r_sig]
    Z_unshrunk = U_r * s_full[:r_sig][None, :]
    Z_sig = U_r * s_shrunk[None, :]

    # Exact Jackson-Mudholkar Q-residual via Pythagoras (0 p x p overhead)
    row_norm2 = np.sum(X_c**2, axis=1)
    proj_norm2 = np.sum(Z_unshrunk**2, axis=1)
    q_raw = np.maximum(0.0, row_norm2 - proj_norm2)

    # Robust winsorized-subspace Q-residual (prevents clustered/extreme spikes from capturing PCs)
    med_col = np.median(X, axis=0)
    mad_col = 1.4826 * np.median(np.abs(X - med_col[None, :]), axis=0)
    mad_col = np.where(mad_col > 1e-8, mad_col, np.maximum(np.std(X, axis=0), 1e-8))
    X_win = np.clip(X, med_col[None, :] - 3.0 * mad_col[None, :], med_col[None, :] + 3.0 * mad_col[None, :])
    X_win_c = X_win - np.mean(X_win, axis=0, keepdims=True)
    U_w, s_w, Vt_w = _exact_thin_svd(X_win_c, max_rank=r_sig)
    # Project original centered X onto robust winsorized directions
    if Vt_w is not None:
        scores_w = X_c @ Vt_w[:r_sig].T
    else:
        # Isometric recovery of V_w via U_w / s_w: X_c @ (X_win_c.T @ U_w / s_w)
        inv_sw = np.where(s_w[:r_sig] > 1e-10, 1.0 / np.maximum(s_w[:r_sig], 1e-10), 0.0)
        Vw_T = (inv_sw[:, None] * (U_w[:, :r_sig].T @ X_win_c))
        scores_w = X_c @ Vw_T.T
    q_rob = np.maximum(0.0, row_norm2 - np.sum(scores_w**2, axis=1))

    # In-subspace Hotelling T^2
    var_r = np.maximum((s_full[:r_sig] ** 2) / max(1, n - 1), 1e-10)
    t2 = np.sum((Z_unshrunk**2) / var_r[None, :], axis=1)

    # Vectorized column-wise rank standardization for Spearman DIVI+ and rank views
    X_rank = rankdata(X, axis=0, method="average")
    X_rank -= np.mean(X_rank, axis=0, keepdims=True)
    sd_rk = np.maximum(np.std(X_rank, axis=0, ddof=1, keepdims=True), 1e-12)
    X_rank /= sd_rk

    ell_E, S_st = _sym_knn_laplacian_smoothness(Z_sig, X_c)
    U_rk, s_rk, _ = _exact_thin_svd(X_rank, max_rank=min(32, rmax))
    Z_rk = U_rk * s_rk[None, :]
    ell_S, _ = _sym_knn_laplacian_smoothness(Z_rk, X_rank)

    # Feature loading energy without full V if Gram-SVD used:
    # V_{k,j} = (X_c^T U_k)_j / s_k
    r_e = min(20, r_sig)
    inv_s = np.where(s_full[:r_e] > 1e-10, 1.0 / np.maximum(s_full[:r_e], 1e-10), 0.0)
    V_e = (inv_s[:, None] * (U_full[:, :r_e].T @ X_c))  # (r_e, p)
    ev_w = s_full[:r_e] ** 2
    ev_w = ev_w / max(float(np.sum(ev_w)), 1e-12)
    e_load = np.sum(ev_w[:, None] * (V_e**2), axis=0)

    s_prior = (_column_pct_rank(ell_E) + _column_pct_rank(ell_S) + _column_pct_rank(e_load)) / 3.0

    return SpectralSummary(
        X_proc=X,
        X_rank=X_rank,
        Z_sig=Z_sig,
        Z_unshrunk=Z_unshrunk,
        U_white=U_r,
        sigma_full=s_full,
        sigma_shrunk=s_shrunk,
        r_sig=r_sig,
        sigma_noise_hat=sigma_noise,
        q_residual_raw=q_raw,
        q_residual_rob=q_rob,
        t2_hotelling=t2,
        s_prior=np.clip(s_prior, 0.0, 1.0),
        s_knn_prior=S_st,
    )
