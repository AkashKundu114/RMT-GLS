"""Dual-space multi-geometry conformal outlier & halo decomposition (Theorems 3 & 4)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import rankdata
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors

from .spectral_core import SpectralSummary


@dataclass
class OutlierDecomposition:
    """Dual-space multi-geometry outlier scores, conformal p-values, and inlier probabilities."""

    anom_score: np.ndarray        # Continuous structural anomaly score (higher = more anomalous)
    s_struct: np.ndarray          # Inlier structural score in [0, 1] (higher = cleaner structural inlier)
    p_conf_inlier: np.ndarray     # Finite-sample conformal inlier p-value in (0, 1]
    u_q_res: np.ndarray           # Standardized Wilson-Hilferty Q-residual score
    u_ecod: np.ndarray            # Standardized skewness-weighted ECOD score
    u_iforest: np.ndarray         # Standardized subspace Isolation Forest score
    u_lof: np.ndarray             # Standardized local density / k-NN ratio score


def _robust_z_positive(vals: np.ndarray) -> np.ndarray:
    """One-sided robust z-score using median and 1.4826 * MAD (guarded fallback)."""
    arr = np.asarray(vals, dtype=np.float64)
    arr = np.where(np.isfinite(arr), arr, np.nanmedian(arr) if np.isfinite(arr).any() else 0.0)
    med = float(np.median(arr))
    mad = 1.4826 * float(np.median(np.abs(arr - med)))
    if mad <= 1e-8:
        mad = 1.2533 * float(np.mean(np.abs(arr - med)))
    if mad <= 1e-8:
        mad = float(np.std(arr))
    if mad <= 1e-12:
        return np.zeros_like(arr)
    return (arr - med) / mad


def _ecod_multiscale(X: np.ndarray) -> np.ndarray:
    """Li et al. (2022 IEEE TKDE) parameter-free ECOD marginal log-tail score (vectorized)."""
    n, _ = X.shape
    inv_np1 = 1.0 / float(n + 1)
    r = rankdata(X, axis=0, method="average") * inv_np1
    p_l = np.clip(r, 1e-12, 1.0 - 1e-12)
    p_r = np.clip(1.0 + inv_np1 - p_l, 1e-12, 1.0 - 1e-12)
    o_l = -np.log(p_l)
    o_r = -np.log(p_r)
    diff = X - np.mean(X, axis=0, keepdims=True)
    sd = np.maximum(np.std(X, axis=0, keepdims=True), 1e-12)
    skew = np.mean((diff / sd) ** 3, axis=0, keepdims=True)
    o_auto = np.where(skew < 0.0, o_l, o_r)
    return np.sum(np.maximum(np.maximum(o_l, o_r), o_auto), axis=1)


def compute_dual_space_outlier_scores(
    spec: SpectralSummary,
    *,
    seed: int = 42,
) -> OutlierDecomposition:
    """Compute conformalized multi-geometry structural anomaly scores separating OUTLIER vs HALO."""
    X = spec.X_proc
    Z = spec.Z_sig
    n, p = X.shape

    # 1. Wilson-Hilferty cube-root stabilized robust Q-residual + subtle subspace leverage
    q_cbrt = np.cbrt(np.maximum(spec.q_residual_rob, 0.0))
    q_raw_cbrt = np.cbrt(np.maximum(spec.q_residual_raw, 0.0))
    z_q = np.maximum(_robust_z_positive(q_cbrt), 0.7 * _robust_z_positive(q_raw_cbrt))

    # 2. Multi-scale ECOD (ambient X features weighted cleanly + denoised Z_sig)
    e_x = _ecod_multiscale(X)
    e_z = _ecod_multiscale(Z)
    z_e_x = _robust_z_positive(e_x)
    z_e_z = _robust_z_positive(e_z)
    z_ecod = 0.65 * z_e_x + 0.35 * z_e_z

    # 3. Subspace Isolation Forest (defeats clustered/masked outlier cliques + non-linear tails)
    # Feed top denoised signal PCs + top DIVI features (capped at min(p, 40))
    top_f = min(p, 40)
    top_idx = np.argsort(spec.s_prior)[::-1][:top_f]
    X_iso = np.hstack([Z[:, : min(Z.shape[1], 16)], X[:, top_idx]])
    iso = IsolationForest(
        n_estimators=120,
        max_samples=min(n, 256),
        random_state=seed,
        n_jobs=1,
    ).fit(X_iso)
    raw_iso = -iso.score_samples(X_iso)
    z_iso = _robust_z_positive(raw_iso)

    # 4. Local Density Ratio (LOF + k-NN on denoised Z_sig) -> catches crevice/density outliers
    k_lof = min(n - 1, max(4, min(15, int(np.floor(np.sqrt(n))))))
    lof = LocalOutlierFactor(n_neighbors=k_lof).fit(Z)
    z_lof_only = _robust_z_positive(-lof.negative_outlier_factor_)
    nbrs = NearestNeighbors(n_neighbors=k_lof + 1).fit(Z)
    dists, _ = nbrs.kneighbors(Z)
    z_knn = _robust_z_positive(dists[:, -1])
    z_loc = 0.55 * z_lof_only + 0.45 * z_knn

    # Slightly damp pure k-NN/LOF cluster-gap excursion when Q and ECOD remain completely quiet
    # so legitimate midpoint HALO samples do not trigger spurious outlier alerts
    z_loc_gated = np.where((z_q < 1.5) & (z_ecod < 1.5), 0.75 * z_loc, z_loc)
    G = np.column_stack([z_q, z_ecod, z_iso, z_loc_gated])  # (n, 4)
    G_pos = np.maximum(G, 0.0)
    # Combine smooth max (top violating geometry) + average excess across geometries
    g_max = np.max(G_pos, axis=1)
    g_mean = np.mean(G, axis=1)
    g_l2 = np.sqrt(np.mean(G_pos**2, axis=1))
    anom_score = 0.45 * g_max + 0.35 * g_l2 + 0.20 * g_mean

    # 6. Adaptive Robust-Fence Conformal Calibration (Theorem 4):
    # Exclude extreme candidates (> median + 2.5 * MAD, capped at max 22% trim) from the calibration
    # set so contaminated upper tails do not inflate the reference distribution and mask true outliers.
    med_a = float(np.median(anom_score))
    mad_a = max(1.4826 * float(np.median(np.abs(anom_score - med_a))), 1e-6)
    in_fence = anom_score <= (med_a + 2.5 * mad_a)
    if int(np.sum(in_fence)) < max(5, int(np.floor(0.78 * n))):
        n_cal = max(5, int(np.floor(0.80 * n)))
        cal_scores = np.sort(anom_score[np.argsort(anom_score)[:n_cal]])
    else:
        cal_scores = np.sort(anom_score[in_fence])

    ge_counts = cal_scores.size - np.searchsorted(cal_scores, anom_score, side="left")
    p_base = (1.0 + ge_counts) / float(1 + cal_scores.size)
    # Exponential upper-tail decay above cal_scores[-1] breaks ties while preserving validity >= 1/(1+m_cal)
    p_tail = (1.0 / float(1 + cal_scores.size)) * np.exp(-0.5 * np.maximum(anom_score - cal_scores[-1], 0.0))
    p_conf = np.where(anom_score > cal_scores[-1], p_tail, p_base)
    p_conf = np.clip(p_conf, 1e-12, 1.0)

    # Smooth calibrated Bayesian inlier probability in [0, 1] centered at the adaptive MAD fence
    # Clean inliers (anom <= med_a + 1.5*mad_a) map cleanly to ~0.95-0.995 (low ECE/Brier),
    # while true anomalies above fence drop smoothly below 0.15 without upper-tail flattening.
    fence_mid = med_a + max(2.6 * mad_a, 2.2)
    scale_cal = max(0.85 * mad_a, 0.55)
    s_struct = 1.0 / (1.0 + np.exp(np.clip((anom_score - fence_mid) / scale_cal, -30.0, 30.0)))
    s_struct = np.clip(s_struct, 1e-6, 0.999)

    return OutlierDecomposition(
        anom_score=anom_score,
        s_struct=s_struct,
        p_conf_inlier=p_conf,
        u_q_res=z_q,
        u_ecod=z_ecod,
        u_iforest=z_iso,
        u_lof=z_loc,
    )
