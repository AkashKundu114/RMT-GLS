"""Vectorized fast-path Stages 1-4 for DMSC_GLS on dense cohorts (n <= 1,500)."""

from __future__ import annotations

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.linalg import eigh
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.sparse.linalg import eigsh
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist, squareform
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import IsolationForest
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.mixture import GaussianMixture

from ..dual_lap_ec import _pearson_cosine_distance
from ..confor_gls.ensemble_views import BaseViewPartition, EnsemblePool, _predict_oob
from ..confor_gls.outlier_engine import OutlierDecomposition, _robust_z_positive
from ..confor_gls.spectral_core import SpectralSummary, _column_pct_rank, _gavish_donoho_omega


def fast_rankdata_cols(X: np.ndarray) -> np.ndarray:
    """Exact column-wise average ranks (single quicksort on tie-free cols, stable double-sort on tied cols)."""
    n, p = X.shape
    if n <= 1 or p == 0:
        return np.ones_like(X, dtype=np.float64)
    Xs = X.astype(np.float32, copy=False) if p > 2000 else X
    o1 = np.argsort(Xs, axis=0, kind="quicksort")
    s1 = np.take_along_axis(Xs, o1, axis=0)
    has_ties = np.any(s1[1:] == s1[:-1], axis=0)
    out_dt = np.float32 if p > 2000 else np.float64
    ranks = np.empty((n, p), dtype=out_dt)
    no_ties = ~has_ties
    if np.any(no_ties):
        seq = np.arange(1.0, n + 1.0, dtype=out_dt)[:, None]
        r_nt = np.empty((n, int(np.sum(no_ties))), dtype=out_dt)
        np.put_along_axis(r_nt, o1[:, no_ties], seq, axis=0)
        ranks[:, no_ties] = r_nt
    if np.any(has_ties):
        Xt = Xs[:, has_ties]
        pt = Xt.shape[1]
        oa = np.argsort(Xt, axis=0, kind="stable")
        od = np.argsort(-Xt, axis=0, kind="stable")
        ra = np.empty((n, pt), dtype=out_dt)
        rd = np.empty((n, pt), dtype=out_dt)
        np.put_along_axis(ra, oa, np.arange(1.0, n + 1.0, dtype=out_dt)[:, None], axis=0)
        np.put_along_axis(rd, od, np.arange(float(n), 0.0, -1.0, dtype=out_dt)[:, None], axis=0)
        ra += rd
        ra *= out_dt(0.5)
        ranks[:, has_ties] = ra
    return ranks


def winsorize_continuous_fast(X: np.ndarray, q_lo: float = 0.005, q_hi: float = 0.995) -> np.ndarray:
    """Vectorized continuous column winsorization (single-pass quantile)."""
    n, p = X.shape
    if n < 25:
        return X.copy()
    Xq = X.astype(np.float32, copy=False) if p > 2000 else X
    qs = np.quantile(Xq, [q_lo, q_hi], axis=0).astype(np.float64, copy=False)
    lo, hi = qs[0], qs[1]
    span_ok = (hi - lo) > 1e-12
    head = np.sort(Xq[: min(n, 40), :], axis=0)
    n_uniq = 1 + np.sum(np.diff(head, axis=0) > 1e-12, axis=0)
    mask = span_ok & (n_uniq > 5)
    if not np.any(mask):
        return X.copy()
    Xw = X.copy()
    Xw[:, mask] = np.clip(Xw[:, mask], lo[None, mask], hi[None, mask])
    return Xw


def compute_dual_feature_weights_fast(
    X: np.ndarray,
    screen_gamma: float = 0.8,
    min_weight: float = 0.10,
) -> tuple[np.ndarray, np.ndarray]:
    """Single-pass percentile MAD-contrast + log-dispersion feature weights."""
    n, p = X.shape
    if p <= 1:
        return np.ones(p, dtype=np.float64), np.ones(p, dtype=np.float64)
    Xq = X.astype(np.float32, copy=False) if p > 2000 else X
    pct = np.percentile(Xq, [10.0, 50.0, 90.0], axis=0).astype(np.float64, copy=False)
    q10, med, q90 = pct[0], pct[1], pct[2]
    mad = np.median(np.abs(Xq - med[None, :].astype(Xq.dtype)), axis=0).astype(np.float64, copy=False)
    sd = np.std(Xq, axis=0).astype(np.float64, copy=False)
    denom = np.maximum(mad, 0.15 * sd + 1e-6)
    contrast = (q90 - q10) / denom

    c_log = np.log1p(np.maximum(contrast, 0.0))
    c_med = float(np.median(c_log))
    c_sd = float(np.std(c_log)) + 1e-6
    z_contrast = (c_log - c_med) / c_sd

    sd_rel = sd / (float(np.median(sd)) + 1e-6)
    sd_log = np.log1p(np.maximum(sd_rel, 0.0))
    z_sd = (sd_log - float(np.median(sd_log))) / (float(np.std(sd_log)) + 1e-6)

    score = screen_gamma * (0.75 * z_contrast + 0.25 * z_sd)
    gates = 1.0 / (1.0 + np.exp(-np.clip(score, -6.0, 6.0)))
    weights = np.clip(gates, min_weight, 1.0).astype(np.float64)
    rank_score = weights * np.maximum(sd_rel, 1e-6)
    return weights, rank_score


def fast_thin_svd(
    X_c: np.ndarray,
    max_rank: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Accelerated thin SVD using randomized range-finder (high-p) or partial Gram eigh."""
    n, p = X_c.shape
    rmax = min(n - 1, p) if max_rank is None else min(max_rank, n - 1, p)
    rmax = max(1, rmax)
    if max_rank is not None and p > 1200 and n > 120 and rmax <= 48:
        # Halko randomized SVD with 1 power iteration on float32: O(n * p * q)
        q = min(n - 1, p, rmax + 12)
        rng = np.random.Generator(np.random.PCG64(42))
        X32 = X_c.astype(np.float32, copy=False)
        Omega = rng.standard_normal(size=(p, q), dtype=np.float32)
        Y = X32 @ Omega
        Q, _ = np.linalg.qr(Y, mode="reduced")
        Z = X32.T @ Q
        Q_z, _ = np.linalg.qr(Z, mode="reduced")
        Y2 = X32 @ Q_z
        Q2, _ = np.linalg.qr(Y2, mode="reduced")
        B = (Q2.T @ X32).astype(np.float64)
        Ub, sb, Vtb = np.linalg.svd(B, full_matrices=False)
        U = Q2.astype(np.float64) @ Ub[:, :rmax]
        return np.ascontiguousarray(U, dtype=np.float64), np.ascontiguousarray(sb[:rmax], dtype=np.float64), Vtb[:rmax]
    if n <= 1500 and p > 2 * n:
        X32 = X_c.astype(np.float32, copy=False) if p > 2000 else X_c
        gram = (X32 @ X32.T).astype(np.float64, copy=False)
        gram = 0.5 * (gram + gram.T)
        if max_rank is not None and rmax < max(n - 4, 1) and rmax <= n // 2:
            evals, evecs = eigh(gram, subset_by_index=[max(0, n - rmax), n - 1], driver="evr")
            evals = np.maximum(evals[::-1], 0.0)
            U = evecs[:, ::-1]
        else:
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


def _sym_knn_laplacian_smoothness_fast(Z_emb: np.ndarray, X_cols: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized normalized Laplacian smoothness + self-tuning Zelnik-Manor affinity."""
    n, _ = X_cols.shape
    k_nn = min(n - 1, max(3, min(15, int(np.floor(np.sqrt(n))))))
    dists = cdist(Z_emb, Z_emb, metric="euclidean")
    np.fill_diagonal(dists, np.inf)

    k_loc = min(n - 2, max(2, min(7, k_nn)))
    part_k = max(k_nn, k_loc + 1)
    top_part = np.partition(dists, kth=min(part_k - 1, n - 1), axis=1)
    sigma_loc = np.maximum(top_part[:, k_loc], 1e-8)

    nbrs = np.argpartition(dists, kth=k_nn - 1, axis=1)[:, :k_nn]
    rows = np.arange(n)[:, None]
    W = np.zeros((n, n), dtype=np.float64)
    W[rows, nbrs] = np.exp(-(dists[rows, nbrs] ** 2) / (sigma_loc[:, None] * sigma_loc[nbrs]))
    W = np.maximum(W, W.T)
    np.fill_diagonal(W, 0.0)

    deg = np.sum(W, axis=1)
    inv_sqrt = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    P_sym = W * (inv_sqrt[:, None] * inv_sqrt[None, :])

    col_norms = np.maximum(np.linalg.norm(X_cols, axis=0), 1e-12)
    X_tilde = X_cols / col_norms[None, :]
    PX = P_sym @ X_tilde
    rq = np.sum(X_tilde * PX, axis=0)
    ell = np.clip(0.5 * (1.0 + rq), 0.0, 1.0)

    S_st = np.exp(-(dists**2) / np.maximum(sigma_loc[:, None] * sigma_loc[None, :], 1e-12))
    np.fill_diagonal(S_st, 1.0)
    return ell, S_st


def compute_spectral_summary_fast(
    X_proc: np.ndarray,
    *,
    max_sig_rank: int = 48,
) -> tuple[SpectralSummary, np.ndarray]:
    """Fast Stage 1 RMT spectral summary + raw column ranks (reused by ECOD)."""
    X = np.asarray(X_proc, dtype=np.float64)
    n, p = X.shape
    X_c = X - np.mean(X, axis=0, keepdims=True)

    U_full, s_full, _ = fast_thin_svd(X_c)
    rmax = s_full.size
    beta = min(n, p) / float(max(n, p))

    s_med = float(np.median(s_full)) if rmax >= 3 else float(np.min(s_full))
    omega = _gavish_donoho_omega(beta)
    tau_gd = max(omega * s_med, 1e-10)
    sigma_noise = max(s_med / max(1e-6, np.sqrt(max(n, p)) * (1.0 - 0.4 * beta)), 1e-8)

    above = int(np.sum(s_full > tau_gd))
    r_sig = max(2, min(max_sig_rank, max(above, min(rmax, max(2, int(np.floor(np.sqrt(n))))))))
    r_sig = min(r_sig, rmax)

    scale_factor = tau_gd / (1.0 + np.sqrt(beta))
    y_vals = s_full[:r_sig] / max(scale_factor, 1e-12)
    edge = 1.0 + np.sqrt(beta) + 1e-6
    disc = np.maximum(0.0, (y_vals**2 - beta - 1.0) ** 2 - 4.0 * beta)
    s_shrunk = np.where(
        y_vals > edge,
        scale_factor * (np.sqrt(disc) / np.maximum(y_vals, 1e-12)),
        0.25 * s_full[:r_sig],
    )

    U_r = U_full[:, :r_sig]
    Z_unshrunk = U_r * s_full[:r_sig][None, :]
    Z_sig = U_r * s_shrunk[None, :]

    row_norm2 = np.sum(X_c**2, axis=1)
    q_raw = np.maximum(0.0, row_norm2 - np.sum(Z_unshrunk**2, axis=1))

    X_med = X.astype(np.float32, copy=False) if p > 2000 else X
    med_col = np.median(X_med, axis=0).astype(np.float64, copy=False)
    mad_col = 1.4826 * np.median(np.abs(X_med - med_col[None, :].astype(X_med.dtype)), axis=0).astype(np.float64, copy=False)
    mad_col = np.where(mad_col > 1e-8, mad_col, np.maximum(np.std(X, axis=0), 1e-8))
    X_win = np.clip(X, med_col[None, :] - 3.0 * mad_col[None, :], med_col[None, :] + 3.0 * mad_col[None, :])
    X_win_c = X_win - np.mean(X_win, axis=0, keepdims=True)
    U_w, s_w, Vt_w = fast_thin_svd(X_win_c, max_rank=r_sig)
    if Vt_w is not None:
        scores_w = X_c @ Vt_w[:r_sig].T
    else:
        inv_sw = np.where(s_w[:r_sig] > 1e-10, 1.0 / np.maximum(s_w[:r_sig], 1e-10), 0.0)
        Vw_T = inv_sw[:, None] * (U_w[:, :r_sig].T @ X_win_c)
        scores_w = X_c @ Vw_T.T
    q_rob = np.maximum(0.0, row_norm2 - np.sum(scores_w**2, axis=1))

    var_r = np.maximum((s_full[:r_sig] ** 2) / max(1, n - 1), 1e-10)
    t2 = np.sum((Z_unshrunk**2) / var_r[None, :], axis=1)

    raw_ranks = fast_rankdata_cols(X) if p <= 2500 else None
    ell_E, S_st = _sym_knn_laplacian_smoothness_fast(Z_sig, X_c)

    r_e = min(20, r_sig)
    inv_s = np.where(s_full[:r_e] > 1e-10, 1.0 / np.maximum(s_full[:r_e], 1e-10), 0.0)
    V_e = inv_s[:, None] * (U_full[:, :r_e].T @ X_c)
    ev_w = s_full[:r_e] ** 2
    ev_w = ev_w / max(float(np.sum(ev_w)), 1e-12)
    e_load = np.sum(ev_w[:, None] * (V_e**2), axis=0)

    if p <= 2500:
        rk_f = raw_ranks
        X_rank = rk_f - np.mean(rk_f, axis=0, keepdims=True)
        sd_rk = np.maximum(np.std(X_rank, axis=0, ddof=1, keepdims=True), 1e-12)
        X_rank /= sd_rk
        U_rk, s_rk, _ = fast_thin_svd(X_rank, max_rank=min(32, rmax))
        Z_rk = U_rk * s_rk[None, :]
        ell_S, _ = _sym_knn_laplacian_smoothness_fast(Z_rk, X_rank)
        s_prior = (_column_pct_rank(ell_E) + _column_pct_rank(ell_S) + _column_pct_rank(e_load)) / 3.0
    else:
        # For ultra-high p (> 2500), rank only top-2500 active features for Spearman views/ell_S
        top_rk = np.sort(np.argsort(ell_E + e_load)[::-1][:2500])
        rk_sub = fast_rankdata_cols(X[:, top_rk])
        rk_sub = rk_sub - np.mean(rk_sub, axis=0, keepdims=True)
        rk_sub /= np.maximum(np.std(rk_sub, axis=0, ddof=1, keepdims=True), 1e-12)
        U_rk, s_rk, _ = fast_thin_svd(rk_sub, max_rank=min(32, rmax))
        Z_rk = U_rk * s_rk[None, :]
        ell_S_sub, _ = _sym_knn_laplacian_smoothness_fast(Z_rk, rk_sub)
        ell_S_full = np.zeros(p, dtype=np.float64)
        ell_S_full[top_rk] = _column_pct_rank(ell_S_sub)
        s_prior = 0.4 * _column_pct_rank(ell_E) + 0.4 * _column_pct_rank(e_load) + 0.2 * ell_S_full
        # Fast standardized fallback on non-top columns so X_rank shape stays (n, p)
        X_rank = X_c.astype(np.float32, copy=True)
        sd_c = np.maximum(np.std(X_rank, axis=0, ddof=1, keepdims=True), np.float32(1e-6))
        X_rank /= sd_c
        X_rank[:, top_rk] = rk_sub.astype(np.float32, copy=False)

    spec = SpectralSummary(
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
    return spec, raw_ranks


def _ecod_from_ranks(X: np.ndarray, ranks: np.ndarray) -> np.ndarray:
    """Compute skewness-adjusted ECOD tail-probability outlier scores from precomputed column ranks."""
    n = X.shape[0]
    inv_np1 = np.float32(1.0 / float(n + 1))
    r = ranks.astype(np.float32, copy=False) * inv_np1
    p_l = np.clip(r, np.float32(1e-7), np.float32(1.0 - 1e-7))
    p_r = np.clip(np.float32(1.0) + inv_np1 - p_l, np.float32(1e-7), np.float32(1.0 - 1e-7))
    o_l = -np.log(p_l)
    o_r = -np.log(p_r)
    X32 = X.astype(np.float32, copy=False)
    diff = X32 - np.mean(X32, axis=0, keepdims=True)
    sd = np.maximum(np.std(X32, axis=0, keepdims=True), np.float32(1e-7))
    diff /= sd
    diff **= 3
    skew = np.mean(diff, axis=0, keepdims=True)
    o_auto = np.where(skew < 0.0, o_l, o_r)
    return np.sum(np.maximum(np.maximum(o_l, o_r), o_auto), axis=1, dtype=np.float64)


def _exact_lof_and_kdist(Z: np.ndarray, k_lof: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact Breunig et al. (2000) LOF and k-th NN distance via single cdist (avoids sklearn loky penalty)."""
    n = Z.shape[0]
    k_eff = min(k_lof, max(1, n - 1))
    if n <= 2:
        return np.ones(n, dtype=np.float64), np.zeros(n, dtype=np.float64)
    if n <= 1500:
        D = cdist(Z, Z, metric="euclidean")
        np.fill_diagonal(D, np.inf)
        nn_idx = np.argpartition(D, kth=k_eff - 1, axis=1)[:, :k_eff]
        rows = np.arange(n)[:, None]
        nn_d = D[rows, nn_idx]
        ord_sub = np.argsort(nn_d, axis=1)
        nn_idx = nn_idx[rows, ord_sub]
        nn_d = nn_d[rows, ord_sub]
    else:
        # O(n log n) cKDTree on top spiked dimensions for n > 1,500 (avoids O(n^2) distance matrix)
        Z_tree = Z[:, : min(Z.shape[1], 14)]
        tree = cKDTree(Z_tree)
        dists_all, idx_all = tree.query(Z_tree, k=k_eff + 1, workers=-1)
        nn_d = dists_all[:, 1:]
        nn_idx = idx_all[:, 1:]

    k_dist = nn_d[:, -1]
    reach_d = np.maximum(nn_d, k_dist[nn_idx])
    lrd = float(k_eff) / np.maximum(np.sum(reach_d, axis=1), 1e-12)
    lof_val = np.mean(lrd[nn_idx], axis=1) / np.maximum(lrd, 1e-12)
    return lof_val, k_dist


def compute_outlier_scores_fast(
    spec: SpectralSummary,
    *,
    raw_ranks: np.ndarray | None = None,
    seed: int = 42,
) -> OutlierDecomposition:
    """Fast Stage 1 dual-space outlier engine (zero loky subprocess overhead)."""
    X = spec.X_proc
    Z = spec.Z_sig
    n, p = X.shape

    q_cbrt = np.cbrt(np.maximum(spec.q_residual_rob, 0.0))
    q_raw_cbrt = np.cbrt(np.maximum(spec.q_residual_raw, 0.0))
    z_q = np.maximum(_robust_z_positive(q_cbrt), 0.7 * _robust_z_positive(q_raw_cbrt))

    if raw_ranks is not None:
        rx = raw_ranks
    elif p <= 2500:
        rx = fast_rankdata_cols(X)
    else:
        # Single-sort ordinal rank on float32 for ECOD on p > 2500 (2.5x faster, full p coverage)
        Xs = X.astype(np.float32, copy=False)
        o1 = np.argsort(Xs, axis=0, kind="quicksort")
        rx = np.empty((n, p), dtype=np.float32)
        np.put_along_axis(rx, o1, np.arange(1.0, n + 1.0, dtype=np.float32)[:, None], axis=0)
    rz = fast_rankdata_cols(Z)
    e_x = _ecod_from_ranks(X, rx)
    e_z = _ecod_from_ranks(Z, rz)
    z_ecod = 0.65 * _robust_z_positive(e_x) + 0.35 * _robust_z_positive(e_z)

    top_f = min(p, 40)
    top_idx = np.argsort(spec.s_prior)[::-1][:top_f]
    X_iso = np.hstack([Z[:, : min(Z.shape[1], 16)], X[:, top_idx]])
    iso = IsolationForest(
        n_estimators=120,
        max_samples=min(n, 256),
        random_state=seed,
        n_jobs=1,
    ).fit(X_iso)
    z_iso = _robust_z_positive(-iso.score_samples(X_iso))

    k_lof = min(n - 1, max(4, min(15, int(np.floor(np.sqrt(n))))))
    lof_val, k_dist = _exact_lof_and_kdist(Z, k_lof)
    z_loc = 0.55 * _robust_z_positive(lof_val) + 0.45 * _robust_z_positive(k_dist)

    z_loc_gated = np.where((z_q < 1.5) & (z_ecod < 1.5), 0.75 * z_loc, z_loc)
    G = np.column_stack([z_q, z_ecod, z_iso, z_loc_gated])
    G_pos = np.maximum(G, 0.0)
    anom_score = 0.45 * np.max(G_pos, axis=1) + 0.35 * np.sqrt(np.mean(G_pos**2, axis=1)) + 0.20 * np.mean(G, axis=1)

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
    p_tail = (1.0 / float(1 + cal_scores.size)) * np.exp(-0.5 * np.maximum(anom_score - cal_scores[-1], 0.0))
    p_conf = np.clip(np.where(anom_score > cal_scores[-1], p_tail, p_base), 1e-12, 1.0)

    fence_mid = med_a + max(2.6 * mad_a, 2.2)
    scale_cal = max(0.85 * mad_a, 0.55)
    s_struct = np.clip(1.0 / (1.0 + np.exp(np.clip((anom_score - fence_mid) / scale_cal, -30.0, 30.0))), 1e-6, 0.999)

    return OutlierDecomposition(
        anom_score=anom_score,
        s_struct=s_struct,
        p_conf_inlier=p_conf,
        u_q_res=z_q,
        u_ecod=z_ecod,
        u_iforest=z_iso,
        u_lof=z_loc,
    )


def _silhouette_01_fast(Z: np.ndarray, labels: np.ndarray, seed: int = 42) -> float:
    """Return silhouette score rescaled to [0, 1], subsampled for large n."""
    uniq = np.unique(labels)
    if uniq.size < 2 or uniq.size >= Z.shape[0]:
        return 0.0
    try:
        ss = min(Z.shape[0], 350) if Z.shape[0] > 350 else None
        return float(0.5 * (1.0 + silhouette_score(Z, labels, sample_size=ss, random_state=seed)))
    except Exception:
        return 0.0


def _fit_spectral_knn_fast(Z: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Cluster Z using a self-tuning k-NN normalized Laplacian and k-means++."""
    n = Z.shape[0]
    k_eff = min(k, n - 1)
    if k_eff < 2:
        return np.zeros(n, dtype=np.int64)
    dists = cdist(Z, Z, metric="euclidean")
    np.fill_diagonal(dists, np.inf)
    k_nn = min(n - 1, max(4, min(16, int(np.ceil(1.6 * np.log2(max(4, n)))))))
    k_sig = min(n - 2, max(2, k_nn // 2))
    part = np.partition(dists, kth=max(k_nn - 1, k_sig), axis=1)
    sig = np.maximum(part[:, k_sig], 1e-8)
    nbrs = np.argpartition(dists, kth=k_nn - 1, axis=1)[:, :k_nn]
    rows = np.arange(n)[:, None]
    W = np.zeros((n, n), dtype=np.float64)
    W[rows, nbrs] = np.exp(-(dists[rows, nbrs] ** 2) / (sig[:, None] * sig[nbrs]))
    W = np.maximum(W, W.T)
    np.fill_diagonal(W, 0.0)
    deg = np.sum(W, axis=1)
    inv_sqrt = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    L_sym = np.eye(n) - W * (inv_sqrt[:, None] * inv_sqrt[None, :])
    L_sym = 0.5 * (L_sym + L_sym.T)
    if n > 250 and k_eff + 4 < n:
        try:
            vals, evecs = eigsh(csr_matrix(L_sym), k=k_eff, which="SM")
            evecs = evecs[:, np.argsort(vals)]
        except Exception:
            _, evecs = eigh(L_sym, subset_by_index=[0, min(n - 1, k_eff) - 1], driver="evr")
    else:
        _, evecs = eigh(L_sym, subset_by_index=[0, min(n - 1, k_eff) - 1], driver="evr")
    norms = np.linalg.norm(evecs, axis=1, keepdims=True)
    emb = np.divide(evecs, norms, out=np.zeros_like(evecs), where=norms > 1e-12)
    return KMeans(n_clusters=k_eff, init="k-means++", n_init=3, max_iter=55, random_state=seed).fit_predict(emb)


def _compute_loo_eci(active: list[BaseViewPartition], n: int) -> list[dict[int, float]]:
    """Compute leave-one-out entropy-based cluster stability indices (ECI) per view."""
    M = len(active)
    in_bag_mask = np.zeros((M, n), dtype=bool)
    for m_idx, p_item in enumerate(active):
        in_bag_mask[m_idx, p_item.S_m] = True

    eci_list: list[dict[int, float]] = []
    for m_idx, p_item in enumerate(active):
        eci_m: dict[int, float] = {}
        for c in np.unique(p_item.y_sub):
            c_idx = p_item.S_m[p_item.y_sub == c]
            if c_idx.size == 0:
                continue
            h_sum = 0.0
            m_eff = 0
            for t_idx in range(M):
                if t_idx == m_idx:
                    continue
                overlap = c_idx[in_bag_mask[t_idx, c_idx]]
                if overlap.size < 2:
                    continue
                _, cnts = np.unique(active[t_idx].y_full_oob[overlap], return_counts=True)
                probs = cnts / float(overlap.size)
                h_t = float(-np.sum(probs * np.log2(np.maximum(probs, 1e-12))))
                norm_h = h_t / max(float(np.log2(max(2, active[t_idx].k_eff))), 1e-12)
                h_sum += norm_h
                m_eff += 1
            eci_m[int(c)] = float(np.exp(-h_sum / float(max(1, m_eff)))) if m_eff > 0 else 0.75
        eci_list.append(eci_m)
    return eci_list


def build_ensemble_fast(
    spec: SpectralSummary,
    *,
    k_regime: str,
    k_target: int | None,
    seed: int = 42,
    n_cand: int = 16,
    max_active: int = 14,
    downweight_outliers: np.ndarray | None = None,
) -> EnsemblePool:
    """Accelerated Stage 2a multi-metric/multi-learner OOB ensemble for n <= 1,500."""
    X = spec.X_proc
    X_rk = spec.X_rank
    n, p = X.shape
    X_work_view = X.astype(np.float32, copy=False) if p > 2000 else X
    X_rk_view = X_rk.astype(np.float32, copy=False) if p > 2000 else X_rk
    rng = np.random.Generator(np.random.PCG64(seed))

    k_max = min(26, max(15, int(np.ceil(1.5 * np.sqrt(n)))), max(2, n - 2))
    thetas = (0.15, 0.25, 0.35, 0.45, 0.55, 0.65)
    view_families = ("euclid_rmt", "cosine_rmt", "spearman_rmt", "corr_unweighted", "whitened_rmt", "noise_jl")
    learners = ("kmeans", "agglom", "spectral_knn", "gmm_diag")

    candidates: list[BaseViewPartition] = []
    d_target = max(1, min(32, max(4, spec.r_sig + 4), max(1, n - 2), p))
    full_svd_cache: dict[tuple[str, float], np.ndarray] = {}

    corr_evec_cache: dict[int, np.ndarray] = {}
    if n >= 12:
        Xc_all = (X - np.mean(X, axis=0, keepdims=True)).astype(np.float32 if p > 2000 else np.float64, copy=False)
        norms_x = np.maximum(np.linalg.norm(Xc_all, axis=1, keepdims=True), 1e-12)
        Xp = Xc_all / norms_x
        S_pear = np.clip((Xp @ Xp.T).astype(np.float64, copy=False), -1.0, 1.0)
        Xr_c = X_rk - np.mean(X_rk, axis=0, keepdims=True)
        norms_r = np.maximum(np.linalg.norm(Xr_c, axis=1, keepdims=True), 1e-12)
        Xrp = Xr_c / norms_r
        S_spear = np.clip((Xrp @ Xrp.T).astype(np.float64, copy=False), -1.0, 1.0)
        d_corr = min(n - 2, max(4, min(20, int(np.ceil(0.07 * n)))))
        _, U_pear = eigh(0.5 * (S_pear + S_pear.T), subset_by_index=[max(0, n - d_corr), n - 1], driver="evr")
        _, U_spear = eigh(0.5 * (S_spear + S_spear.T), subset_by_index=[max(0, n - d_corr), n - 1], driver="evr")
        corr_evec_cache[0] = U_pear[:, ::-1]
        corr_evec_cache[1] = U_spear[:, ::-1]

    for m in range(n_cand):
        theta_m = thetas[m % len(thetas)]
        g_m = 1.0 / (1.0 + np.exp(-np.clip((spec.s_prior - theta_m) / 0.15, -40.0, 40.0)))
        vf = view_families[m % len(view_families)]
        learner = learners[(m // len(view_families)) % len(learners)]

        is_sub = m < int(np.floor(0.75 * n_cand))
        if is_sub and n >= 12:
            n_sub = max(6, int(np.ceil(0.80 * n)))
            S_m = np.sort(rng.choice(n, size=n_sub, replace=False)).astype(np.int64)
            mask_in = np.zeros(n, dtype=bool)
            mask_in[S_m] = True
            O_m = np.flatnonzero(~mask_in).astype(np.int64)
        else:
            S_m = np.arange(n, dtype=np.int64)
            O_m = np.empty(0, dtype=np.int64)

        # On p > 800, row subsampling already provides OOB diversity; reuse full_svd_cache to avoid redundant high-p SVDs
        drop_p = 0.85 if (m % 2 == 0 and p <= 800) else 1.0
        if drop_p < 1.0 and p >= 8:
            keep_c = rng.random(p) < drop_p
            if np.sum(keep_c) < 2:
                keep_c[:2] = True
        else:
            keep_c = None

        cache_key = (vf, theta_m)
        if keep_c is None and cache_key in full_svd_cache:
            Z_view = full_svd_cache[cache_key]
        else:
            c_sl = slice(None) if keep_c is None else keep_c
            gm_sl = g_m[c_sl].astype(X_work_view.dtype, copy=False)
            if vf == "euclid_rmt":
                X_v = X_work_view[:, c_sl] * gm_sl[None, :]
                X_vc = X_v - np.mean(X_v, axis=0, keepdims=True)
                Uv, sv, _ = fast_thin_svd(X_vc, max_rank=d_target)
                Z_view = Uv * sv[None, :]
            elif vf == "cosine_rmt":
                X_v = X_work_view[:, c_sl] * gm_sl[None, :]
                norms = np.maximum(np.linalg.norm(X_v, axis=1, keepdims=True), 1e-12)
                X_vn = X_v / norms
                X_vnc = X_vn - np.mean(X_vn, axis=0, keepdims=True)
                Uv, sv, _ = fast_thin_svd(X_vnc, max_rank=d_target)
                Z_view = Uv * sv[None, :]
            elif vf == "spearman_rmt":
                X_v = X_rk_view[:, c_sl] * gm_sl[None, :]
                X_vc = X_v - np.mean(X_v, axis=0, keepdims=True)
                Uv, sv, _ = fast_thin_svd(X_vc, max_rank=d_target)
                Z_view = Uv * sv[None, :]
            elif vf == "whitened_rmt":
                k_w = min(max(4, min(spec.r_sig + 4, 24)), spec.sigma_full.size)
                X_v = X_work_view[:, c_sl] * gm_sl[None, :]
                X_vc = X_v - np.mean(X_v, axis=0, keepdims=True)
                Uv, _, _ = fast_thin_svd(X_vc, max_rank=k_w)
                Z_view = Uv * np.sqrt(max(2, n))
            elif vf == "corr_unweighted":
                U_c = corr_evec_cache.get(m % 2, spec.U_white)
                d_sub = max(3, min(U_c.shape[1], int(np.ceil((0.04 + 0.015 * (m % 3)) * n))))
                Z_view = U_c[:, :d_sub] * np.sqrt(max(2, n))
            else:
                X_v = X_work_view[:, c_sl] * gm_sl[None, :]
                p_eff = X_v.shape[1]
                r_int = rng.integers(0, 6, size=(p_eff, d_target), dtype=np.int8)
                scale_jl = np.float32(np.sqrt(3.0 / d_target))
                R_jl = np.where(r_int == 0, -scale_jl, np.where(r_int == 5, scale_jl, np.float32(0.0))).astype(
                    X_work_view.dtype, copy=False
                )
                Z_jl = (X_v @ R_jl).astype(np.float64, copy=False)
                sd_jl = max(float(np.std(Z_jl)), 1e-8)
                Z_view = Z_jl + rng.normal(0.0, 0.06 * sd_jl, size=Z_jl.shape)
            if keep_c is None and vf != "noise_jl":
                full_svd_cache[cache_key] = Z_view

        K_m = int(k_target) if (k_regime == "fixed_k" and k_target is not None) else int(2 + (m % max(1, k_max - 1)))
        K_m = min(K_m, max(2, S_m.size - 1))

        Z_sub = Z_view[S_m]
        sub_seed = int(rng.integers(0, 2**31 - 1))
        try:
            if learner == "kmeans":
                sw = downweight_outliers[S_m] if downweight_outliers is not None else None
                y_sub = KMeans(n_clusters=K_m, init="k-means++", n_init=3, max_iter=55, random_state=sub_seed).fit_predict(
                    Z_sub, sample_weight=sw
                )
            elif learner == "agglom":
                link = "average" if vf == "cosine_rmt" else "ward"
                metric = "cosine" if vf == "cosine_rmt" else "euclidean"
                y_sub = AgglomerativeClustering(n_clusters=K_m, linkage=link, metric=metric).fit_predict(Z_sub)
            elif learner == "spectral_knn":
                y_sub = _fit_spectral_knn_fast(Z_sub, K_m, sub_seed)
            else:
                d_gmm = min(Z_sub.shape[1], 16)
                y_sub = GaussianMixture(
                    n_components=K_m, covariance_type="diag", n_init=2, max_iter=60, reg_covar=1e-4, random_state=sub_seed
                ).fit_predict(Z_sub[:, :d_gmm])
        except Exception:
            y_sub = KMeans(n_clusters=K_m, n_init=4, random_state=sub_seed).fit_predict(Z_sub)

        y_sub = np.asarray(y_sub, dtype=np.int64)
        uniq_sub = np.unique(y_sub)
        if uniq_sub.size < 2:
            continue

        y_full, margin_oob = _predict_oob(Z_view, S_m, O_m, y_sub)
        sil_view = _silhouette_01_fast(Z_sub, y_sub, seed=sub_seed)

        A_m = np.zeros((n, n), dtype=np.float32)
        a_sub = (y_sub[:, None] == y_sub[None, :]).astype(np.float32)
        A_m[np.ix_(S_m, S_m)] = a_sub
        M_m = np.zeros((n, n), dtype=np.float32)
        M_m[np.ix_(S_m, S_m)] = 1.0

        candidates.append(
            BaseViewPartition(
                y_sub=y_sub,
                y_full_oob=y_full,
                S_m=S_m,
                O_m=O_m,
                margin_oob=margin_oob,
                k_eff=int(uniq_sub.size),
                view_family=vf,
                learner=learner,
                sil_view=sil_view,
                A_sub=A_m,
                M_sub=M_m,
            )
        )

    if not candidates:
        km = KMeans(n_clusters=max(2, k_target or 2), n_init=6, random_state=seed).fit_predict(spec.Z_sig)
        S_all = np.arange(n, dtype=np.int64)
        A0 = (km[:, None] == km[None, :]).astype(np.float32)
        M0 = np.ones((n, n), dtype=np.float32)
        candidates = [
            BaseViewPartition(
                y_sub=km, y_full_oob=km, S_m=S_all, O_m=np.empty(0, dtype=np.int64),
                margin_oob=np.empty(0, dtype=np.float64), k_eff=int(np.unique(km).size),
                view_family="fallback", learner="kmeans", sil_view=_silhouette_01_fast(spec.Z_sig, km, seed=seed),
                A_sub=A0, M_sub=M0,
            )
        ]

    candidates.sort(key=lambda c: c.sil_view, reverse=True)
    active: list[BaseViewPartition] = []
    for cand in candidates:
        is_dup = False
        for kept in active:
            if cand.view_family == kept.view_family and cand.learner == kept.learner:
                shared = np.intersect1d(cand.S_m, kept.S_m)
                if shared.size >= 4 and adjusted_rand_score(cand.y_full_oob[shared], kept.y_full_oob[shared]) > 0.94:
                    is_dup = True
                    break
        if not is_dup:
            active.append(cand)
        if len(active) >= max_active:
            break

    M = len(active)
    tot_M = np.zeros((n, n), dtype=np.float64)
    tot_MA = np.zeros((n, n), dtype=np.float64)
    for p_item in active:
        tot_M += p_item.M_sub
        tot_MA += p_item.M_sub * p_item.A_sub

    eci_list = _compute_loo_eci(active, n)
    return EnsemblePool(
        partitions=active,
        eci=eci_list,
        tot_MA=tot_MA,
        tot_M=tot_M,
        ari_matrix=np.eye(M, dtype=np.float64),
    )


def _spearman_distance_fast(X: np.ndarray) -> np.ndarray:
    """Compute pairwise Spearman correlation distance (or column-rank Euclidean for p < 15)."""
    n, p = X.shape
    if n <= 1:
        return np.zeros((n, n), dtype=np.float64)
    if p >= 15:
        Xr = fast_rankdata_cols(X.T).T
        Xrc = Xr - np.mean(Xr, axis=1, keepdims=True)
        norms = np.maximum(np.linalg.norm(Xrc, axis=1, keepdims=True), 1e-12)
        Xrn = Xrc / norms
        D = np.clip(1.0 - np.clip(Xrn @ Xrn.T, -1.0, 1.0), 0.0, 2.0)
    else:
        X_colrank = fast_rankdata_cols(X) / float(n)
        D = cdist(X_colrank, X_colrank, metric="euclidean")
    np.fill_diagonal(D, 0.0)
    return 0.5 * (D + D.T)


def _norm_laplacian_partial(D: np.ndarray, max_dims: int) -> np.ndarray:
    """Partial eigh for global RBF normalized Laplacian eigenvectors (avoids O(n^3) full decomposition)."""
    n = D.shape[0]
    if n <= 2:
        return np.eye(n, dtype=np.float64)
    scale = float(np.max(D))
    if scale <= 1e-12:
        return np.eye(n, dtype=np.float64)
    A = np.exp(-D / (scale + 1e-12))
    A = np.maximum(0.5 * (A + A.T), 1e-8)
    np.fill_diagonal(A, 0.0)
    deg = np.sum(A, axis=1)
    d_is = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    L_sym = np.eye(n) - (d_is[:, None] * A) * d_is[None, :]
    L_sym = 0.5 * (L_sym + L_sym.T)
    k_need = min(n - 1, max_dims + 1)
    if k_need + 2 < n:
        vals, vecs = eigh(L_sym, subset_by_index=[0, k_need], driver="evr")
        order = np.argsort(vals)
        return vecs[:, order[1 : max_dims + 1]]
    vals, vecs = np.linalg.eigh(L_sym)
    order = np.argsort(vals)
    return vecs[:, order[1 : max_dims + 1]]


def _self_tuning_knn_laplacian_partial(
    D_dist: np.ndarray, max_dims: int, knn_k_frac: float = 0.06
) -> np.ndarray:
    """Partial eigensolver for self-tuning mutual-kNN normalized Laplacian."""
    n = D_dist.shape[0]
    if n <= 3:
        return np.eye(n, dtype=np.float64)
    k_loc = int(np.clip(round(knn_k_frac * n), 3, min(10, n - 1)))
    k_nb = int(np.clip(round(knn_k_frac * n * 1.5), 4, min(12, n - 1)))
    part = np.partition(D_dist, kth=min(k_loc, n - 1), axis=1)
    sigma = np.maximum(part[:, min(k_loc, n - 1)], 1e-6)
    A = np.exp(-(D_dist**2) / (sigma[:, None] * sigma[None, :] + 1e-12))

    # Exclude self (0 on diag): partition on D_dist + diag(inf)
    D_no_self = D_dist.copy()
    np.fill_diagonal(D_no_self, np.inf)
    nn_idx = np.argpartition(D_no_self, kth=min(k_nb - 1, n - 1), axis=1)[:, :k_nb]
    mask = np.zeros((n, n), dtype=np.float64)
    mask[np.arange(n)[:, None], nn_idx] = 1.0
    mask = np.maximum(mask, mask.T)
    A = A * mask + 1e-6
    A = 0.5 * (A + A.T)
    np.fill_diagonal(A, 0.0)

    deg = np.sum(A, axis=1)
    d_is = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    L_sym = np.eye(n) - (d_is[:, None] * A) * d_is[None, :]
    L_sym = 0.5 * (L_sym + L_sym.T)
    hi = min(n - 1, max_dims - 1)
    if n > 280 and hi + 4 < n:
        try:
            vals, vecs = eigsh(csr_matrix(L_sym), k=hi + 1, which="SM")
            return vecs[:, np.argsort(vals)]
        except Exception:
            pass
    if hi + 2 < n:
        vals, vecs = eigh(L_sym, subset_by_index=[0, hi], driver="evr")
        return vecs[:, np.argsort(vals)]
    vals, vecs = np.linalg.eigh(L_sym)
    return vecs[:, np.argsort(vals)[:max_dims]]


def append_dms_views_fast(
    pool: EnsemblePool,
    X_win: np.ndarray,
    w_feat: np.ndarray,
    rank_score: np.ndarray,
    *,
    k_use: int,
    k_regime: str = "fixed_k",
    seed: int,
    top_spear_cap: int = 1500,
    knn_k_frac: float = 0.06,
) -> None:
    """Append DualLap-EC non-Euclidean spectral views to pool using partial eigensolvers."""
    n, p = X_win.shape
    X_screened = X_win * w_feat[None, :]
    max_dims = min(max(16, k_use + 8, int(round(0.08 * n)) + 2), max(2, n - 1))

    D_cos = _pearson_cosine_distance(X_screened)
    if p > top_spear_cap:
        top_idx = np.sort(np.argsort(rank_score)[::-1][:top_spear_cap])
        X_top = X_win[:, top_idx] * w_feat[top_idx][None, :]
    else:
        X_top = X_screened
    D_spear = _spearman_distance_fast(X_top)

    spec_bank = {
        "glap_cos": _norm_laplacian_partial(D_cos, max_dims=max_dims),
        "glap_spear": _norm_laplacian_partial(D_spear, max_dims=max_dims),
        "knn_cos": _self_tuning_knn_laplacian_partial(D_cos, max_dims=max_dims, knn_k_frac=knn_k_frac),
    }

    d_mid = min(n - 1, max(k_use + 3, int(round(0.05 * n))))
    d_hi = min(n - 1, max(d_mid + 2, min(16, int(round(0.08 * n)))))
    d_k = min(n - 1, max(2, k_use))
    d_k2 = min(n - 1, max(k_use + 2, 4))

    S_all = np.arange(n, dtype=np.int64)
    O_empty = np.empty(0, dtype=np.int64)
    M_full = np.ones((n, n), dtype=np.float32)

    spec_specs = (
        ("glap_cos", "specdual_glap_cos", d_mid, False),
        ("glap_cos", "specdual_glap_cos", d_hi, False),
        ("glap_spear", "specdual_glap_spear", d_mid, False),
        ("glap_spear", "specdual_glap_spear", d_hi, False),
        ("knn_cos", "specdual_knn_cos", d_k, True),
        ("knn_cos", "specdual_knn_cos", d_k2, False),
    )

    k_max_unk = min(14, max(2, n - 1))
    unk_k_cycle = (2, 3, 4, min(k_max_unk, max(2, k_use)), 5, min(k_max_unk, max(6, k_use)))

    for v_idx, (bank_key, fam_name, d_req, row_norm) in enumerate(spec_specs):
        k_v = k_use if k_regime == "fixed_k" else min(max(2, unk_k_cycle[v_idx]), max(2, n - 1))
        Z = spec_bank[bank_key]
        d_take = min(d_req if k_regime == "fixed_k" else max(k_v + 2, d_req if v_idx < 4 else k_v), Z.shape[1])
        Zd = Z[:, :d_take]
        if row_norm:
            rn = np.linalg.norm(Zd, axis=1, keepdims=True)
            Zd = np.where(rn > 1e-12, Zd / np.maximum(rn, 1e-12), Zd)
        lbl = KMeans(
            n_clusters=k_v,
            n_init=3,
            max_iter=60,
            random_state=seed + 101 + 17 * v_idx + d_req,
        ).fit_predict(Zd).astype(np.int64)

        A_full = (lbl[:, None] == lbl[None, :]).astype(np.float32)
        np.fill_diagonal(A_full, 1.0)
        sil_v = _silhouette_01_fast(Zd, lbl, seed=seed + v_idx)
        uniq_c = np.unique(lbl)
        eci_dict = {int(c): max(0.35, min(0.95, 0.5 + 0.45 * sil_v)) for c in uniq_c}

        pool.partitions.append(
            BaseViewPartition(
                y_sub=lbl,
                y_full_oob=lbl,
                S_m=S_all,
                O_m=O_empty,
                margin_oob=np.empty(0, dtype=np.float64),
                k_eff=int(uniq_c.size),
                view_family=fam_name,
                learner="kmeans_spectral",
                sil_view=sil_v,
                A_sub=A_full,
                M_sub=M_full,
            )
        )
        pool.eci.append(eci_dict)
        pool.tot_MA += A_full
        pool.tot_M += M_full


def compute_oob_switching_fast(pool: EnsemblePool, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized float32 LOO local reliability q_{mi}, global OOB switching p_switch, and OOB margin."""
    M = len(pool.partitions)
    q_loc_mat = np.full((M, n), 0.5, dtype=np.float64)
    switch_sum = np.zeros(n, dtype=np.float64)
    switch_cnt = np.zeros(n, dtype=np.int64)
    margin_sum = np.zeros(n, dtype=np.float64)
    margin_cnt = np.zeros(n, dtype=np.int64)

    tot_MA32 = pool.tot_MA.astype(np.float32, copy=False)
    tot_M32 = pool.tot_M.astype(np.float32, copy=False)
    buf = np.empty((n, n), dtype=np.float32)

    for m_idx, p_item in enumerate(pool.partitions):
        A_m = p_item.A_sub.astype(np.float32, copy=False)
        M_m = p_item.M_sub.astype(np.float32, copy=False)
        D_loo = tot_M32 - M_m
        np.maximum(D_loo, 0.0, out=D_loo)
        np.multiply(M_m, A_m, out=buf)
        np.subtract(tot_MA32, buf, out=buf)
        A_loo = np.divide(buf, D_loo, out=np.full((n, n), 0.5, dtype=np.float32), where=D_loo > 0)

        in_mask = np.zeros(n, dtype=bool)
        in_mask[p_item.S_m] = True

        uniq_c, cnts = np.unique(p_item.y_sub, return_counts=True)
        singleton_c = uniq_c[cnts < 2]
        is_singleton_sub = (
            np.isin(p_item.y_sub, singleton_c) if singleton_c.size > 0 else np.zeros(p_item.S_m.size, dtype=bool)
        )

        col_ok = in_mask[None, :] & (D_loo > 0)
        np.fill_diagonal(col_ok, False)
        cnt_ok = np.sum(col_ok, axis=1)
        np.subtract(A_m, A_loo, out=buf)
        np.abs(buf, out=buf)
        buf *= col_ok
        diff_sum = np.sum(buf, axis=1, dtype=np.float64)
        q_vec = np.where(cnt_ok > 0, 1.0 - diff_sum / np.maximum(cnt_ok, 1), 0.50)
        q_loc_mat[m_idx, p_item.S_m] = np.where(is_singleton_sub, 0.12, q_vec[p_item.S_m])

        if p_item.O_m.size > 0:
            y_o = p_item.y_full_oob[p_item.O_m]
            A_oob_in = (y_o[:, None] == p_item.y_full_oob[None, :]).astype(np.float32)
            ok_oob = in_mask[None, :] & (D_loo[p_item.O_m] > 0)
            cnt_oob = np.sum(ok_oob, axis=1)
            dis_oob = np.sum(np.abs(A_oob_in - A_loo[p_item.O_m]) * ok_oob, axis=1, dtype=np.float64)
            valid_o = cnt_oob > 0
            idx_v = p_item.O_m[valid_o]
            switch_sum[idx_v] += dis_oob[valid_o] / cnt_oob[valid_o]
            switch_cnt[idx_v] += 1
            margin_sum[p_item.O_m] += p_item.margin_oob
            margin_cnt[p_item.O_m] += 1

    p_switch = np.where(switch_cnt > 0, switch_sum / np.maximum(switch_cnt, 1), 1.0 - np.mean(q_loc_mat, axis=0))
    mean_margin = np.where(margin_cnt > 0, margin_sum / np.maximum(margin_cnt, 1), 0.50)
    return q_loc_mat, np.clip(p_switch, 0.0, 1.0), np.clip(mean_margin, 0.0, 1.0)


def compute_rho_baselines_fast(
    pool: EnsemblePool,
    q_loc_mat: np.ndarray,
    out: OutlierDecomposition,
    *,
    rho_min: float = 0.05,
    rho_max: float = 0.94,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-view sample reliabilities (rho), chance co-association baselines (b_m), and ECI weights."""
    M = len(pool.partitions)
    n = out.s_struct.shape[0]
    rho_mat = np.clip(0.60 * q_loc_mat + 0.40 * out.s_struct[None, :], rho_min, rho_max)
    b_m = np.empty(M, dtype=np.float64)
    E_mat = np.ones((M, n), dtype=np.float64)
    for m_idx, p_item in enumerate(pool.partitions):
        _, cnts = np.unique(p_item.y_sub, return_counts=True)
        probs = cnts / float(max(1, p_item.S_m.size))
        b_m[m_idx] = float(np.sum(probs**2))
        eci_dict = pool.eci[m_idx]
        max_lbl = max(int(np.max(p_item.y_sub)), 0)
        lut = np.full(max_lbl + 1, 0.75, dtype=np.float64)
        for k_c, v_c in eci_dict.items():
            if 0 <= k_c <= max_lbl:
                lut[k_c] = v_c
        E_mat[m_idx, p_item.S_m] = lut[p_item.y_sub]
    return rho_mat, b_m, E_mat


def solve_gls_weights(
    T_sample: np.ndarray,
    M_sample: np.ndarray,
    *,
    use_gls: bool = True,
    fast_gls_gate: bool = True,
    b_m: np.ndarray | None = None,
    k_regime: str = "fixed_k",
) -> tuple[np.ndarray, str]:
    """Solve shrinkage-regularized Correlated-GLS weights with closed-form KKT / uniform-fallback gate."""
    # Downweights redundant/correlated views via LOO residual covariance so they do not
    # double-count, while the uniform gate avoids overfitting when view variances match.
    M = T_sample.shape[0]
    if not use_gls or M < 3:
        return np.full(M, 1.0 / max(1, M), dtype=np.float64), "uniform"

    tot_T = np.sum(T_sample * M_sample, axis=0)
    tot_C = np.sum(M_sample, axis=0)
    c_loo = tot_C[None, :] - M_sample
    mean_loo = np.divide(
        tot_T[None, :] - T_sample * M_sample,
        c_loo,
        out=np.full_like(T_sample, 0.5),
        where=c_loo > 0,
    )
    R_err = np.where((M_sample > 0) & (c_loo > 0), T_sample - mean_loo, 0.0)
    # In unknown_k, views span different K_m so null Bernoulli variance b_m*(1-b_m) varies across K_m;
    # scale-normalize R_err by sqrt(b_m*(1-b_m)) so high-K views do not starve K=2,3 views.
    if k_regime == "unknown_k" and b_m is not None:
        scale_km = np.sqrt(np.maximum(b_m * (1.0 - b_m), 0.05))
        R_err = R_err / scale_km[:, None]
    Sigma = (R_err @ R_err.T) / float(max(1, T_sample.shape[1]))
    diag_raw = np.maximum(np.diag(Sigma), 1e-4)
    Sigma_reg = 0.65 * Sigma + 0.35 * np.diag(diag_raw) + 1e-4 * np.eye(M)
    lam_ess = (0.25 if k_regime == "unknown_k" else 0.08) * float(np.mean(np.diag(Sigma_reg)))

    if fast_gls_gate:
        cv_diag = float(np.std(diag_raw)) / max(float(np.mean(diag_raw)), 1e-8)
        if cv_diag < 0.06:
            return np.full(M, 1.0 / M, dtype=np.float64), "uniform_gate"
        # Closed-form unconstrained ridge-GLS: if strictly positive, it is exact KKT global minimum!
        A_qp = Sigma_reg + lam_ess * np.eye(M)
        try:
            w_cf = np.linalg.solve(A_qp, np.ones(M, dtype=np.float64))
            if np.all(w_cf > 0.0):
                w_cf /= float(np.sum(w_cf))
                return w_cf, "closed_form_kkt"
        except np.linalg.LinAlgError:
            pass

    w0 = np.full(M, 1.0 / M, dtype=np.float64)
    res_opt = minimize(
        lambda w: float(w @ Sigma_reg @ w + lam_ess * float(np.sum(w**2))),
        w0,
        jac=lambda w: 2.0 * (Sigma_reg @ w + lam_ess * w),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * M,
        constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0), "jac": lambda w: np.ones(M)},
    )
    w_gls = np.maximum(res_opt.x if res_opt.success else w0, 0.0)
    w_gls /= max(float(np.sum(w_gls)), 1e-12)
    return w_gls, "slsqp"


def _wanmi_fast(cand: np.ndarray, pool: EnsemblePool, w_part: np.ndarray) -> float:
    """Compute GLS-weighted average NMI between a candidate partition and ensemble views."""
    tot = 0.0
    w_sum = 0.0
    for m_idx, p_item in enumerate(pool.partitions):
        wm = float(w_part[m_idx])
        if wm <= 0.0:
            continue
        nmi = float(normalized_mutual_info_score(p_item.y_sub, cand[p_item.S_m], average_method="arithmetic"))
        tot += wm * nmi
        w_sum += wm
    return tot / max(w_sum, 1e-12)


def _pc_normal_null_ratio_fast(Z: np.ndarray, labels: np.ndarray, seed: int) -> float:
    """Compute observed-to-Gaussian-null silhouette ratio to gate unimodal null cohorts."""
    uniq = np.unique(labels)
    k = int(uniq.size)
    n = Z.shape[0]
    if k < 2 or k >= n:
        return 0.0
    ss = min(n, 400) if n > 400 else None
    try:
        sil_obs = max(0.0, float(silhouette_score(Z, labels, sample_size=ss, random_state=seed)))
    except Exception:
        return 0.0
    rng = np.random.Generator(np.random.PCG64(seed + 999))
    stds = np.std(Z, axis=0)
    null_sils = []
    for b in range(2):
        Z_n = rng.normal(0.0, stds, size=Z.shape)
        yn = KMeans(n_clusters=k, n_init=2, max_iter=35, random_state=seed + 50 + b).fit_predict(Z_n)
        try:
            null_sils.append(max(0.0, float(silhouette_score(Z_n, yn, sample_size=ss, random_state=seed + b))))
        except Exception:
            null_sils.append(0.0)
    return float(sil_obs / max(float(np.mean(null_sils)), 0.03))


def spectral_extract_and_select_k_fast(
    H: np.ndarray,
    spec: SpectralSummary,
    *,
    k_regime: str,
    k_target: int | None,
    seed: int,
    diffuse_steps: int = 2,
    pool: EnsemblePool | None = None,
    w_part: np.ndarray | None = None,
) -> tuple[np.ndarray, int, float, np.ndarray]:
    """Vectorized Stage 4 sparse mutual-kNN + MST extraction & fast K-selection (n <= 1,500)."""
    n = H.shape[0]
    H_sym = np.clip(0.5 * (H + H.T), 0.0, 1.0)
    np.fill_diagonal(H_sym, 1.0)

    k_graph = min(n - 1, max(5, min(20, int(np.ceil(1.6 * np.log2(max(4, n)))) + 2)))
    H_no_diag = H_sym.copy()
    np.fill_diagonal(H_no_diag, -np.inf)
    top_nbrs = np.argpartition(-H_no_diag, kth=k_graph - 1, axis=1)[:, :k_graph]
    mutual = np.zeros((n, n), dtype=bool)
    mutual[np.arange(n)[:, None], top_nbrs] = True
    mutual &= mutual.T
    W = np.where(mutual, H_sym, 0.0)

    D_mst = np.clip(1.0 - H_sym, 0.0, 1.0)
    np.fill_diagonal(D_mst, 0.0)
    mst = minimum_spanning_tree(csr_matrix(D_mst)).toarray()
    mst_sym = (mst > 0) | (mst.T > 0)
    W = np.where(mst_sym, np.maximum(W, np.maximum(H_sym, 1e-4)), W)
    np.fill_diagonal(W, 0.0)

    deg = np.sum(W, axis=1)
    inv_sqrt = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    P_sym = W * (inv_sqrt[:, None] * inv_sqrt[None, :])
    P_sym = 0.5 * (P_sym + P_sym.T)

    if diffuse_steps == 2:
        P_base = P_sym + 0.25 * np.eye(n)
        P_diff = P_base @ P_base
        d_diff = np.maximum(np.diag(P_diff), 1e-12)
        H_diff = np.clip(P_diff / np.sqrt(d_diff[:, None] * d_diff[None, :]), 0.0, 1.0)
        np.fill_diagonal(H_diff, 1.0)
    elif diffuse_steps > 2:
        P_diff = np.linalg.matrix_power(P_sym + 0.25 * np.eye(n), diffuse_steps)
        d_diff = np.maximum(np.diag(P_diff), 1e-12)
        H_diff = np.clip(P_diff / np.sqrt(d_diff[:, None] * d_diff[None, :]), 0.0, 1.0)
        np.fill_diagonal(H_diff, 1.0)
    else:
        H_diff = H_sym

    k_max = min(26, max(15, int(np.ceil(1.5 * np.sqrt(n)))), max(2, n - 2))
    k_need = min(n - 1, (k_target if (k_regime == "fixed_k" and k_target is not None) else k_max) + 1)

    L_sym = np.eye(n, dtype=np.float64) - P_sym
    L_sym = 0.5 * (L_sym + L_sym.T)
    if n > 280 and k_need + 4 < n:
        try:
            evals, evecs = eigsh(csr_matrix(L_sym), k=k_need, which="SM")
            ord_e = np.argsort(evals)
            evals = evals[ord_e]
            evecs = evecs[:, ord_e]
        except Exception:
            evals, evecs = eigh(L_sym, subset_by_index=[0, k_need - 1], driver="evr")
    else:
        evals, evecs = eigh(L_sym, subset_by_index=[0, k_need - 1], driver="evr")

    D_condensed = squareform(D_mst, checks=False)
    Z_avg = linkage(D_condensed, method="average")
    Z_comp = linkage(D_condensed, method="complete")

    def _spectral_km(K_val: int, s_val: int, n_init: int = 10) -> np.ndarray:
        U_k = evecs[:, : min(K_val, evecs.shape[1])]
        norms = np.linalg.norm(U_k, axis=1, keepdims=True)
        emb = np.divide(U_k, norms, out=np.zeros_like(U_k), where=norms > 1e-12)
        return KMeans(n_clusters=K_val, init="k-means++", n_init=n_init, max_iter=80, random_state=s_val).fit_predict(emb)

    ss_sil = min(n, 400) if n > 400 else None

    def _best_extractor_for_k(K_val: int, s_val: int, n_init: int = 10) -> np.ndarray:
        y_spec = _spectral_km(K_val, s_val, n_init=n_init)
        if pool is None or w_part is None:
            return y_spec
        y_avg = fcluster(Z_avg, t=K_val, criterion="maxclust").astype(np.int64) - 1
        y_comp = fcluster(Z_comp, t=K_val, criterion="maxclust").astype(np.int64) - 1
        best_y = y_spec
        best_crit = -np.inf
        for yc in (y_spec, y_avg, y_comp):
            uniq_y, cnts_y = np.unique(yc, return_counts=True)
            if uniq_y.size < 2 or (np.any(cnts_y < 2) and n >= 2 * K_val):
                continue
            wanmi = _wanmi_fast(yc, pool, w_part)
            try:
                sil_h = 0.5 * (1.0 + float(silhouette_score(D_mst, yc, metric="precomputed", sample_size=ss_sil, random_state=s_val)))
            except Exception:
                sil_h = 0.0
            crit = 0.70 * wanmi + 0.30 * sil_h
            if crit > best_crit:
                best_crit = crit
                best_y = yc
        return best_y

    if k_regime == "fixed_k":
        assert k_target is not None
        lbl = _best_extractor_for_k(min(k_target, n - 1), seed, n_init=8)
        r_null = _pc_normal_null_ratio_fast(spec.Z_sig, lbl, seed)
        return lbl.astype(np.int64), int(np.unique(lbl).size), r_null, H_diff

    rng_ps = np.random.Generator(np.random.PCG64(seed + 13))
    best_score = -np.inf
    best_k = 2
    for k in range(2, min(k_max, n - 1) + 1):
        U_k = evecs[:, : min(k, evecs.shape[1])]
        norms = np.linalg.norm(U_k, axis=1, keepdims=True)
        emb = np.divide(U_k, norms, out=np.zeros_like(U_k), where=norms > 1e-12)
        cand = KMeans(n_clusters=k, init="k-means++", n_init=5, max_iter=60, random_state=seed + k).fit_predict(emb)
        uniq_c, cnts_c = np.unique(cand, return_counts=True)
        if uniq_c.size < 2 or (np.any(cnts_c < 2) and n >= 2 * k):
            continue

        ps_scores = []
        for b in range(2):
            perm = rng_ps.permutation(n)
            ha, hb = perm[: n // 2], perm[n // 2 :]
            if ha.size < k + 1 or hb.size < k + 1:
                continue
            km_a = KMeans(n_clusters=k, n_init=2, max_iter=50, random_state=seed + 100 * k + b).fit(emb[ha])
            ya_on_b = km_a.predict(emb[hb])
            yb = KMeans(n_clusters=k, n_init=2, max_iter=50, random_state=seed + 200 * k + b).fit_predict(emb[hb])
            min_co = 1.0
            for c_b in np.unique(yb):
                idx_cb = np.flatnonzero(yb == c_b)
                if idx_cb.size < 2:
                    continue
                bc = np.bincount(ya_on_b[idx_cb])
                same_pairs = int(np.sum(bc * (bc - 1)))
                tot_pairs = idx_cb.size * (idx_cb.size - 1)
                min_co = min(min_co, float(same_pairs / max(1, tot_pairs)))
            ps_scores.append(min_co)
        ps_val = float(np.mean(ps_scores)) if ps_scores else 0.0

        # Vectorized cluster contrast via H_sym @ G
        G = (cand[:, None] == uniq_c[None, :]).astype(np.float64)
        HG = H_sym @ G
        sz = cnts_c.astype(np.float64)
        sum_in = np.sum(G * HG, axis=0) - sz
        sum_out = np.sum(HG, axis=0) - np.sum(G * HG, axis=0)
        mu_in = sum_in / np.maximum(sz * (sz - 1.0), 1.0)
        mu_out = sum_out / np.maximum(sz * (n - sz), 1.0)
        valid_c = (sz >= 2) & (sz < n)
        contrast_val = float(np.mean(np.where(valid_c, np.maximum(0.0, mu_in - mu_out), 0.0)))

        try:
            sil_val = 0.5 * (1.0 + float(silhouette_score(D_mst, cand, metric="precomputed", sample_size=ss_sil, random_state=seed + k)))
        except Exception:
            sil_val = 0.0

        gap = 0.0
        if k < evals.size:
            gap = max(0.0, float(evals[k] - evals[k - 1])) / max(float(evals[k]), 1e-8)

        parsimony = 0.08 * float(k - 2) / max(3.0, float(np.sqrt(n)))
        score_k = 0.45 * ps_val + 0.25 * contrast_val + 0.25 * sil_val + 0.10 * min(1.0, gap) - parsimony
        if score_k > best_score:
            best_score, best_k = score_k, k

    best_lbl = _best_extractor_for_k(best_k, seed + best_k, n_init=10)
    r_null = _pc_normal_null_ratio_fast(spec.Z_sig, best_lbl, seed)
    return best_lbl.astype(np.int64), best_k, r_null, H_sym
