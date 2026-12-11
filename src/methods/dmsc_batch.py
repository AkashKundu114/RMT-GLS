"""Zero-label-leakage unsupervised batch-axis detection and deconfounding for DMSC_GLS."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.linalg import eigh
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import silhouette_score


def _winsorize_for_pca(X: np.ndarray, z_cap: float = 4.5) -> np.ndarray:
    """Clip extreme per-column spikes quickly so outliers do not create fake batch PCs."""
    n, p = X.shape
    if p > 1000:
        # X_proc is already z-scored; fast quantile-free clip avoids O(n*p) median partitions
        return np.clip(X, -5.5, 5.5)
    # Only run median/MAD on columns that actually contain large excursions
    col_max = np.max(np.abs(X), axis=0)
    heavy = col_max > 5.0
    if not np.any(heavy):
        return X
    Xw = X.copy()
    Xh = Xw[:, heavy]
    med = np.median(Xh, axis=0, keepdims=True)
    mad = 1.4826 * np.median(np.abs(Xh - med), axis=0, keepdims=True)
    sd = np.std(Xh, axis=0, keepdims=True)
    scale = np.where(mad > 1e-8, mad, np.maximum(sd, 1e-8))
    Xw[:, heavy] = np.clip(Xh, med - z_cap * scale, med + z_cap * scale)
    return Xw


def _leading_pcs(X: np.ndarray, r_max: int) -> np.ndarray:
    """Compute top r_max PC score coordinates in O(min(n, p)^2) without full SVD."""
    n, p = X.shape
    rmax = min(r_max, n - 1, p)
    if rmax < 1:
        return np.zeros((n, 1), dtype=np.float64)
    Xc = X - np.mean(X, axis=0, keepdims=True)
    if n <= 1500 and p > 2 * n:
        X32 = Xc.astype(np.float32, copy=False) if p > 2000 else Xc
        G = (X32 @ X32.T).astype(np.float64, copy=False)
        G = 0.5 * (G + G.T)
        lo = max(0, n - rmax)
        evals, evecs = eigh(G, subset_by_index=[lo, n - 1], driver="evr")
        evals = np.maximum(evals[::-1], 0.0)
        return evecs[:, ::-1] * np.sqrt(evals)[None, :]
    if p <= 256:
        # Covariance eigendecomposition (p x p) is O(n * p^2 + p^3), fast even for n=20,000
        C = (Xc.T @ Xc).astype(np.float64, copy=False)
        C = 0.5 * (C + C.T)
        lo = max(0, p - rmax)
        evals, V = eigh(C, subset_by_index=[lo, p - 1], driver="evr")
        V = V[:, ::-1]
        return Xc @ V
    svd = TruncatedSVD(n_components=rmax, random_state=42)
    return svd.fit_transform(Xc)


def detect_and_deconfound_batch(
    X_proc: np.ndarray,
    *,
    seed: int = 42,
) -> tuple[np.ndarray, bool, dict[str, Any]]:
    """Detect technical batch axes without label/K leakage and apply within-batch harmonization.

    Strictly zero-label-leakage: uses only the unlabeled feature matrix ``X_proc``.
    Gated conservatively so clean biological cohorts are untouched while multi-batch
    location-scale, multifactor, block, and monotone nonlinear shifts are harmonized.
    """
    X = np.asarray(X_proc, dtype=np.float64)
    n, p = X.shape
    if n < 30 or p < 4:
        return X, False, {"batch_detected": False}

    # Technical batch axes span >40% of features; deterministic striding for p > 2,000 cuts detection to ~30ms
    if p > 2000:
        step = max(1, p // 2000)
        X_det = X[:, ::step]
    else:
        X_det = X
    p_det = X_det.shape[1]

    X_win = _winsorize_for_pca(X_det)
    Z = _leading_pcs(X_win, r_max=16)

    # For n > 1,500, evaluate MNN mixing and silhouettes on a deterministic subsample for O(n) speed
    rng = np.random.Generator(np.random.PCG64(seed + 313))
    if n > 800:
        sub_idx = np.sort(rng.choice(n, size=800, replace=False))
    else:
        sub_idx = np.arange(n, dtype=np.int64)
    n_sub = int(sub_idx.size)
    Z_sub = Z[sub_idx]
    X_sub = X_win[sub_idx]

    best: tuple[int, int, np.ndarray, float, float, float, float, float] | None = None
    best_score = -1.0

    # Require broad feature participation, orthogonal-subspace MNN mixing + covariance
    # alignment, and anti-collapse verification so genuine biological subtypes are never
    # mistaken for technical batches while pervasive batch shifts are harmonized.
    for r_b, B_cand in ((1, 2), (2, 3), (2, 4), (3, 3)):
        if Z.shape[1] < r_b + 3 or n < B_cand * 14:
            continue
        Zb_sub = Z_sub[:, :r_b]
        Zr_sub = Z_sub[:, r_b : min(r_b + 10, Z_sub.shape[1])]

        km = KMeans(n_clusters=B_cand, n_init=8, max_iter=80, random_state=seed + 11 * B_cand + r_b)
        b_sub = km.fit_predict(Zb_sub)
        cnts_sub = np.bincount(b_sub, minlength=B_cand)
        if np.min(cnts_sub) < max(8, int(0.08 * n_sub)):
            continue

        sil_b = float(silhouette_score(Zb_sub, b_sub))
        if sil_b < 0.62:
            continue

        # 1. Broad feature participation: fraction of features shifted across candidate batches
        mu_all = np.mean(X_sub, axis=0)
        var_all = np.maximum(np.var(X_sub, axis=0), 1e-8)
        r2_cols = np.zeros(p_det, dtype=np.float64)
        for b in range(B_cand):
            m = b_sub == b
            r2_cols += (cnts_sub[b] / float(n_sub)) * (((np.mean(X_sub[m], axis=0) - mu_all) ** 2) / var_all)
        frac_r2 = float(np.mean(r2_cols > 0.08))
        med_r2 = float(np.median(r2_cols))
        if frac_r2 < 0.42:
            continue

        # 2. Orthogonal subspace cross-batch MNN/k-NN mixing ratio
        k_mnn = min(5, int(np.min(cnts_sub)) - 1)
        if k_mnn < 2:
            continue
        D_zr = cdist(Zr_sub, Zr_sub, metric="euclidean")
        np.fill_diagonal(D_zr, np.inf)
        nn_idx = np.argpartition(D_zr, kth=k_mnn - 1, axis=1)[:, :k_mnn]
        cross_frac = float(np.mean(b_sub[nn_idx] != b_sub[:, None]))
        exp_cross = 1.0 - float(np.sum((cnts_sub / float(n_sub)) ** 2))
        mix_norm = cross_frac / max(exp_cross, 1e-6)
        if mix_norm < 0.45:
            continue

        # 3. Orthogonal subspace covariance alignment across candidate batches
        covs = []
        for b in range(B_cand):
            C = np.cov(Zr_sub[b_sub == b], rowvar=False)
            covs.append(C / max(float(np.linalg.norm(C, "fro")), 1e-12))
        pair_cos = [float(np.sum(covs[i] * covs[j])) for i in range(B_cand) for j in range(i + 1, B_cand)]
        mean_cov = float(np.mean(pair_cos))

        # Two conservative high-precision gates:
        # Gate A: strong crisp batch axis (e.g., high-dim multifactor / block / 2-batch / nonlinear)
        gate_a = (sil_b >= 0.78) and (frac_r2 >= 0.45) and (mix_norm >= 0.45)
        # Gate B: moderate batch axis + strong parallel orthogonal biological covariance across batches
        gate_b = (sil_b >= 0.68) and (frac_r2 >= 0.55) and (mix_norm >= 0.50) and (mean_cov >= 0.68)
        if not (gate_a or gate_b):
            continue

        # Anti-collapse verification: residualizing candidate batches must preserve genuine clusterability
        Xd_sub = np.empty_like(X_sub)
        for b in range(B_cand):
            m = b_sub == b
            Xb = X_sub[m]
            Xd_sub[m] = (Xb - np.mean(Xb, axis=0, keepdims=True)) / np.maximum(np.std(Xb, axis=0, keepdims=True), 0.15)
        Xd_sub = (Xd_sub - np.mean(Xd_sub, axis=0, keepdims=True)) / np.maximum(np.std(Xd_sub, axis=0, keepdims=True), 1e-12)
        Zd_sub = _leading_pcs(Xd_sub, r_max=min(6, Zr_sub.shape[1]))
        d_chk = min(4, Zd_sub.shape[1])
        best_deconf_ex = -1.0
        stds_d = np.std(Zd_sub[:, :d_chk], axis=0)
        for k_chk in (2, 3):
            if n_sub <= k_chk + 2:
                continue
            yk = KMeans(n_clusters=k_chk, n_init=3, max_iter=50, random_state=seed + k_chk).fit_predict(Zd_sub[:, :d_chk])
            if np.unique(yk).size < 2:
                continue
            s_obs = float(silhouette_score(Zd_sub[:, :d_chk], yk))
            Zg = rng.normal(0.0, stds_d, size=(n_sub, d_chk))
            yg = KMeans(n_clusters=k_chk, n_init=2, max_iter=40, random_state=seed + 10 + k_chk).fit_predict(Zg)
            s_null = float(silhouette_score(Zg, yg)) if np.unique(yg).size >= 2 else 0.0
            best_deconf_ex = max(best_deconf_ex, s_obs - s_null)

        if best_deconf_ex < 0.04:
            continue

        score = sil_b + 0.5 * mean_cov + 0.5 * mix_norm + 0.3 * med_r2 + 0.5 * best_deconf_ex
        if score > best_score:
            best_score = score
            # Predict batch labels across all n samples using fitted centroids on Z[:, :r_b]
            b_full = km.predict(Z[:, :r_b]) if n > 800 else b_sub
            best = (B_cand, r_b, b_full, sil_b, mean_cov, mix_norm, frac_r2, best_deconf_ex)

    if best is None:
        return X, False, {"batch_detected": False}

    B_cand, r_b, b_full, sil_b, mean_cov, mix_norm, frac_r2, deconf_ex = best

    # Empirical-Bayes-style within-batch location-scale harmonization (using winsorized batch stats for robustness)
    X_win_all = _winsorize_for_pca(X)
    X_harm = np.empty_like(X)
    for b in range(B_cand):
        m = b_full == b
        if not np.any(m):
            continue
        Xb_w = X_win_all[m]
        mu_b = np.mean(Xb_w, axis=0, keepdims=True)
        sd_b = np.maximum(np.std(Xb_w, axis=0, keepdims=True), 0.15)
        X_harm[m] = (X[m] - mu_b) / sd_b

    # Global re-standardization
    sd_glob = np.std(X_harm, axis=0, keepdims=True)
    X_harm = (X_harm - np.mean(X_harm, axis=0, keepdims=True)) / np.where(sd_glob > 1e-12, sd_glob, 1.0)
    return X_harm, True, {
        "batch_detected": True,
        "n_batches_est": int(B_cand),
        "batch_rank": int(r_b),
        "sil_b": float(sil_b),
        "cov_align": float(mean_cov),
        "mix_norm": float(mix_norm),
        "frac_r2": float(frac_r2),
        "deconf_sil_ex": float(deconf_ex),
    }
