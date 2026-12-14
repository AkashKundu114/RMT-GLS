"""O(n * m) anchor/bipartite approximation Stages 1-4 for DMSC_GLS on large cohorts (n > 1,500)."""

from __future__ import annotations

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.linalg import eigh
from scipy.spatial.distance import cdist, squareform
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture

from .dmsc_fast import (
    _silhouette_01_fast,
    _wanmi_fast,
    compute_outlier_scores_fast,
    fast_rankdata_cols,
    solve_gls_weights,
)
from ..confor_gls.ensemble_views import BaseViewPartition, EnsemblePool, _predict_oob
from ..confor_gls.outlier_engine import OutlierDecomposition
from ..confor_gls.spectral_core import SpectralSummary, _column_pct_rank, _gavish_donoho_omega


def choose_anchor_count(n: int) -> int:
    """Select m << n anchors: m = min(256, max(64, int(sqrt(n) * 4)))."""
    return min(n - 1, min(256, max(64, int(np.sqrt(n) * 4))))


def _select_anchor_indices(Z: np.ndarray, m: int, seed: int) -> np.ndarray:
    """Select m diverse representative sample indices via fast KMeans centroids on spike-guarded Z."""
    n = Z.shape[0]
    m_eff = min(m, n)
    rng = np.random.Generator(np.random.PCG64(seed + 701))
    sub_n = min(n, 2000)
    sub_idx = rng.choice(n, size=sub_n, replace=False) if n > sub_n else np.arange(n, dtype=np.int64)
    Z_use = Z[:, : min(Z.shape[1], 24)]
    # Clip extreme spikes (>4 std) during anchor placement so rare spikes do not monopolize anchors
    sd_z = np.maximum(np.std(Z_use, axis=0, keepdims=True), 1e-8)
    Z_anc_space = np.clip(Z_use, -4.0 * sd_z, 4.0 * sd_z)
    km = KMeans(n_clusters=m_eff, init="k-means++", n_init=1, max_iter=12, random_state=seed).fit(Z_anc_space[sub_idx])
    centers = km.cluster_centers_
    D_mc = cdist(centers, Z_anc_space, metric="euclidean")
    order = np.argsort(D_mc, axis=1)
    chosen: list[int] = []
    seen: set[int] = set()
    for a in range(m_eff):
        for cand in order[a]:
            ic = int(cand)
            if ic not in seen:
                seen.add(ic)
                chosen.append(ic)
                break
    if len(chosen) < m_eff:
        for ic in range(0, n, max(1, n // m_eff)):
            if ic not in seen:
                seen.add(ic)
                chosen.append(ic)
                if len(chosen) >= m_eff:
                    break
    return np.asarray(chosen[:m_eff], dtype=np.int64)


def _anchor_svd(X_c: np.ndarray, max_rank: int) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Fast O(n * p^2) or TruncatedSVD thin decomposition for n > 1,500."""
    n, p = X_c.shape
    rmax = max(1, min(max_rank, n - 1, p))
    if p <= 256:
        C = (X_c.T @ X_c).astype(np.float64, copy=False)
        C = 0.5 * (C + C.T)
        lo = max(0, p - rmax)
        evals, V = eigh(C, subset_by_index=[lo, p - 1], driver="evr")
        evals = np.maximum(evals[::-1], 0.0)
        V = V[:, ::-1]
        s = np.sqrt(evals)
        inv_s = np.where(s > 1e-10, 1.0 / np.maximum(s, 1e-10), 0.0)
        U = (X_c @ V) * inv_s[None, :]
        return np.ascontiguousarray(U), np.ascontiguousarray(s), np.ascontiguousarray(V.T)
    svd = TruncatedSVD(n_components=rmax, random_state=42)
    scores = svd.fit_transform(X_c)
    s = svd.singular_values_
    U = np.divide(scores, np.maximum(s[None, :], 1e-12))
    return U, s, svd.components_


def _bipartite_eig_from_affinity(B: np.ndarray, max_dims: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute top singular vectors of normalized bipartite affinity D_r^{-1/2} B D_c^{-1/2} in O(n*m^2 + m^3)."""
    n, m = B.shape
    dr = np.maximum(np.sum(B, axis=1), 1e-12)
    dc = np.maximum(np.sum(B, axis=0), 1e-12)
    B_norm = (B / np.sqrt(dr)[:, None]) / np.sqrt(dc)[None, :]
    G = B_norm.T @ B_norm
    G = 0.5 * (G + G.T)
    k_need = min(m, max_dims)
    lo = max(0, m - k_need)
    evals, V = eigh(G, subset_by_index=[lo, m - 1], driver="evr")
    evals = np.maximum(evals[::-1], 0.0)
    V = V[:, ::-1]
    sig = np.sqrt(evals)
    inv_sig = np.where(sig > 1e-10, 1.0 / np.maximum(sig, 1e-10), 0.0)
    U = (B_norm @ V) * inv_sig[None, :]
    return U, evals


def _bipartite_knn_smoothness(
    Z_emb: np.ndarray,
    anc_idx: np.ndarray,
    X_cols: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """O(n * m * p) bipartite self-tuning smoothness and n x m anchor prior."""
    n, m = Z_emb.shape[0], anc_idx.size
    D_nm = cdist(Z_emb, Z_emb[anc_idx], metric="euclidean")
    k_loc_n = min(m - 1, 7)
    k_loc_a = min(n - 1, 7)
    sig_n = np.maximum(np.partition(D_nm, kth=k_loc_n, axis=1)[:, k_loc_n], 1e-8)
    sig_a = np.maximum(np.partition(D_nm, kth=k_loc_a, axis=0)[k_loc_a, :], 1e-8)

    # Full n x m self-tuning prior
    B_prior = np.exp(-(D_nm**2) / np.maximum(sig_n[:, None] * sig_a[None, :], 1e-12))

    # Sparse top-k_b bipartite affinity for smoothness Rayleigh quotient
    k_b = min(m, 12)
    top_a = np.argpartition(D_nm, kth=k_b - 1, axis=1)[:, :k_b]
    W_b = np.zeros((n, m), dtype=np.float64)
    rows = np.arange(n)[:, None]
    W_b[rows, top_a] = B_prior[rows, top_a]

    dr = np.maximum(np.sum(W_b, axis=1), 1e-12)
    dc = np.maximum(np.sum(W_b, axis=0), 1e-12)
    P_b = (W_b / np.sqrt(dr)[:, None]) / np.sqrt(dc)[None, :]

    col_norms = np.maximum(np.linalg.norm(X_cols, axis=0), 1e-12)
    X_tilde = X_cols / col_norms[None, :]
    # P_sym @ X_tilde = P_b @ (P_b.T @ X_tilde) -> O(n * m * p)
    PX = P_b @ (P_b.T @ X_tilde)
    rq = np.sum(X_tilde * PX, axis=0)
    ell = np.clip(0.5 * (1.0 + rq), 0.0, 1.0)
    return ell, B_prior


def compute_anchor_spectral_and_outliers(
    X_proc: np.ndarray,
    *,
    seed: int = 42,
    max_sig_rank: int = 48,
) -> tuple[SpectralSummary, OutlierDecomposition, np.ndarray, np.ndarray]:
    """Compute O(n * m) spectral summary, anchor indices, bipartite prior, and outlier scores."""
    X = np.asarray(X_proc, dtype=np.float64)
    n, p = X.shape
    X_c = X - np.mean(X, axis=0, keepdims=True)
    m = choose_anchor_count(n)

    if p <= 256:
        U_full, s_full, Vt_full = _anchor_svd(X_c, max_rank=p)
        s_med = float(np.median(s_full)) if s_full.size >= 3 else float(np.min(s_full))
    else:
        # Estimate bulk singular value scale on a subsample, then run TruncatedSVD(64)
        rng = np.random.Generator(np.random.PCG64(seed + 19))
        sub_idx = rng.choice(n, size=min(n, 600), replace=False)
        Xs = X_c[sub_idx]
        Gs = (Xs @ Xs.T) if p > 2 * Xs.shape[0] else None
        if Gs is not None:
            ev_s = np.linalg.eigvalsh(0.5 * (Gs + Gs.T))
            s_sub = np.sqrt(np.maximum(ev_s[::-1][:-1], 0.0))
        else:
            s_sub = np.linalg.svd(Xs, compute_uv=False)
        s_med = float(np.median(s_sub)) * np.sqrt(float(n) / float(sub_idx.size))
        U_full, s_full, Vt_full = _anchor_svd(X_c, max_rank=min(64, n - 1, p))

    rmax = s_full.size
    beta = min(n, p) / float(max(n, p))
    omega = _gavish_donoho_omega(beta)
    tau_gd = max(omega * s_med, 1e-10)
    sigma_noise = max(s_med / max(1e-6, np.sqrt(max(n, p)) * (1.0 - 0.4 * beta)), 1e-8)

    above = int(np.sum(s_full > tau_gd))
    r_sig = max(2, min(max_sig_rank, max(above, min(rmax, 12))))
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

    med_col = np.median(X, axis=0)
    mad_col = 1.4826 * np.median(np.abs(X - med_col[None, :]), axis=0)
    mad_col = np.where(mad_col > 1e-8, mad_col, np.maximum(np.std(X, axis=0), 1e-8))
    X_win = np.clip(X, med_col[None, :] - 3.0 * mad_col[None, :], med_col[None, :] + 3.0 * mad_col[None, :])
    X_win_c = X_win - np.mean(X_win, axis=0, keepdims=True)
    U_w, s_w, Vt_w = _anchor_svd(X_win_c, max_rank=r_sig)
    if Vt_w is not None:
        scores_w = X_c @ Vt_w[:r_sig].T
    else:
        inv_sw = np.where(s_w[:r_sig] > 1e-10, 1.0 / np.maximum(s_w[:r_sig], 1e-10), 0.0)
        Vw_T = inv_sw[:, None] * (U_w[:, :r_sig].T @ X_win_c)
        scores_w = X_c @ Vw_T.T
    q_rob = np.maximum(0.0, row_norm2 - np.sum(scores_w**2, axis=1))

    var_r = np.maximum((s_full[:r_sig] ** 2) / max(1, n - 1), 1e-10)
    t2 = np.sum((Z_unshrunk**2) / var_r[None, :], axis=1)

    raw_ranks = fast_rankdata_cols(X)
    X_rank = raw_ranks - np.mean(raw_ranks, axis=0, keepdims=True)
    sd_rk = np.maximum(np.std(X_rank, axis=0, ddof=1, keepdims=True), 1e-12)
    X_rank = X_rank / sd_rk

    anc_idx = _select_anchor_indices(Z_sig, m=m, seed=seed)
    ell_E, B_knn_prior = _bipartite_knn_smoothness(Z_sig, anc_idx, X_c)
    U_rk, s_rk, _ = _anchor_svd(X_rank, max_rank=min(32, rmax))
    Z_rk = U_rk * s_rk[None, :]
    ell_S, _ = _bipartite_knn_smoothness(Z_rk, anc_idx, X_rank)

    r_e = min(20, r_sig)
    if Vt_full is not None and Vt_full.shape[0] >= r_e:
        V_e = Vt_full[:r_e]
    else:
        inv_s = np.where(s_full[:r_e] > 1e-10, 1.0 / np.maximum(s_full[:r_e], 1e-10), 0.0)
        V_e = inv_s[:, None] * (U_full[:, :r_e].T @ X_c)
    ev_w = s_full[:r_e] ** 2
    ev_w = ev_w / max(float(np.sum(ev_w)), 1e-12)
    e_load = np.sum(ev_w[:, None] * (V_e**2), axis=0)
    s_prior = (_column_pct_rank(ell_E) + _column_pct_rank(ell_S) + _column_pct_rank(e_load)) / 3.0

    # Placeholder 1x1 s_knn_prior in SpectralSummary (never allocate n x n!)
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
        s_knn_prior=np.empty((0, 0), dtype=np.float64),
    )
    out = compute_outlier_scores_fast(spec, raw_ranks=raw_ranks, seed=seed)
    return spec, out, anc_idx, B_knn_prior


def _anchor_agglom(Z_sub: np.ndarray, Z_anc: np.ndarray, k: int, metric: str = "euclidean") -> np.ndarray:
    """Scalable O(n * m) agglomerative clustering via anchor-prototype linkage + nearest-anchor propagation."""
    k_eff = min(k, max(2, Z_anc.shape[0] - 1))
    link = "average" if metric == "cosine" else "ward"
    y_anc = AgglomerativeClustering(n_clusters=k_eff, linkage=link, metric=metric).fit_predict(Z_anc)
    D_sa = cdist(Z_sub, Z_anc, metric=metric)
    return y_anc[np.argmin(D_sa, axis=1)].astype(np.int64)


def _anchor_spectral_knn(Z_sub: np.ndarray, Z_anc: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Scalable O(n * m) bipartite anchor spectral clustering."""
    n_sub, m = Z_sub.shape[0], Z_anc.shape[0]
    k_eff = min(k, max(2, m - 1))
    D_sa = cdist(Z_sub, Z_anc, metric="euclidean")
    k_b = min(m, max(4, min(14, int(np.ceil(1.5 * np.log2(max(4, n_sub)))))))
    k_sig = min(m - 1, max(2, k_b // 2))
    sig_s = np.maximum(np.partition(D_sa, kth=k_sig, axis=1)[:, k_sig], 1e-8)
    sig_a = np.maximum(np.partition(D_sa, kth=min(n_sub - 1, k_sig), axis=0)[min(n_sub - 1, k_sig), :], 1e-8)
    top_a = np.argpartition(D_sa, kth=k_b - 1, axis=1)[:, :k_b]
    B = np.zeros((n_sub, m), dtype=np.float64)
    rows = np.arange(n_sub)[:, None]
    B[rows, top_a] = np.exp(-(D_sa[rows, top_a] ** 2) / np.maximum(sig_s[:, None] * sig_a[top_a], 1e-12))
    U, _ = _bipartite_eig_from_affinity(B, max_dims=k_eff)
    norms = np.linalg.norm(U, axis=1, keepdims=True)
    emb = np.divide(U, norms, out=np.zeros_like(U), where=norms > 1e-12)
    return KMeans(n_clusters=k_eff, init="k-means++", n_init=3, max_iter=50, random_state=seed).fit_predict(emb)


def build_anchor_ensemble(
    spec: SpectralSummary,
    anc_idx: np.ndarray,
    *,
    k_regime: str,
    k_target: int | None,
    seed: int = 42,
    n_cand: int = 18,
    max_active: int = 15,
    downweight_outliers: np.ndarray | None = None,
) -> EnsemblePool:
    """Build O(n * m) anchor-bipartite multi-metric/multi-learner ensemble (no n x n matrices)."""
    X = spec.X_proc
    X_rk = spec.X_rank
    n, p = X.shape
    m_anc = anc_idx.size
    rng = np.random.Generator(np.random.PCG64(seed))

    k_max = min(26, max(15, int(np.ceil(1.5 * np.sqrt(n)))), max(2, n - 2))
    thetas = (0.15, 0.25, 0.35, 0.45, 0.55, 0.65)
    view_families = ("euclid_rmt", "cosine_rmt", "spearman_rmt", "corr_unweighted", "whitened_rmt", "noise_jl")
    learners = ("kmeans", "agglom", "spectral_knn", "gmm_diag")

    candidates: list[BaseViewPartition] = []
    d_target = max(1, min(32, max(4, spec.r_sig + 4), max(1, n - 2), p))
    full_svd_cache: dict[tuple[str, float], np.ndarray] = {}

    # O(n * p * d_corr) SC3-inspired unweighted Pearson & Spearman embeddings without n x n Gram
    corr_evec_cache: dict[int, np.ndarray] = {}
    d_corr = min(p, max(4, min(20, int(np.ceil(0.07 * min(n, 400))))))
    Xc_all = X - np.mean(X, axis=0, keepdims=True)
    Xp = Xc_all / np.maximum(np.linalg.norm(Xc_all, axis=1, keepdims=True), 1e-12)
    U_pear, _, _ = _anchor_svd(Xp, max_rank=d_corr)
    Xr_c = X_rk - np.mean(X_rk, axis=0, keepdims=True)
    Xrp = Xr_c / np.maximum(np.linalg.norm(Xr_c, axis=1, keepdims=True), 1e-12)
    U_spear, _, _ = _anchor_svd(Xrp, max_rank=d_corr)
    corr_evec_cache[0] = U_pear
    corr_evec_cache[1] = U_spear

    for m in range(n_cand):
        theta_m = thetas[m % len(thetas)]
        g_m = 1.0 / (1.0 + np.exp(-np.clip((spec.s_prior - theta_m) / 0.15, -40.0, 40.0)))
        vf = view_families[m % len(view_families)]
        learner = learners[(m // len(view_families)) % len(learners)]

        is_sub = m < int(np.floor(0.75 * n_cand))
        if is_sub:
            n_sub = max(6, int(np.ceil(0.80 * n)))
            S_m = np.sort(rng.choice(n, size=n_sub, replace=False)).astype(np.int64)
            mask_in = np.zeros(n, dtype=bool)
            mask_in[S_m] = True
            O_m = np.flatnonzero(~mask_in).astype(np.int64)
        else:
            S_m = np.arange(n, dtype=np.int64)
            O_m = np.empty(0, dtype=np.int64)

        drop_p = 0.85 if (m % 2 == 0) else 1.0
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
            if vf == "euclid_rmt":
                X_v = X[:, c_sl] * g_m[c_sl][None, :]
                X_vc = X_v - np.mean(X_v, axis=0, keepdims=True)
                Uv, sv, _ = _anchor_svd(X_vc, max_rank=d_target)
                Z_view = Uv * sv[None, :]
            elif vf == "cosine_rmt":
                X_v = X[:, c_sl] * g_m[c_sl][None, :]
                X_vn = X_v / np.maximum(np.linalg.norm(X_v, axis=1, keepdims=True), 1e-12)
                X_vnc = X_vn - np.mean(X_vn, axis=0, keepdims=True)
                Uv, sv, _ = _anchor_svd(X_vnc, max_rank=d_target)
                Z_view = Uv * sv[None, :]
            elif vf == "spearman_rmt":
                X_v = X_rk[:, c_sl] * g_m[c_sl][None, :]
                X_vc = X_v - np.mean(X_v, axis=0, keepdims=True)
                Uv, sv, _ = _anchor_svd(X_vc, max_rank=d_target)
                Z_view = Uv * sv[None, :]
            elif vf == "whitened_rmt":
                k_w = min(max(4, min(spec.r_sig + 4, 24)), spec.sigma_full.size)
                X_v = X[:, c_sl] * g_m[c_sl][None, :]
                X_vc = X_v - np.mean(X_v, axis=0, keepdims=True)
                Uv, _, _ = _anchor_svd(X_vc, max_rank=k_w)
                Z_view = Uv * np.sqrt(max(2, n))
            elif vf == "corr_unweighted":
                U_c = corr_evec_cache.get(m % 2, spec.U_white)
                d_sub = max(3, min(U_c.shape[1], 10 + 3 * (m % 3)))
                Z_view = U_c[:, :d_sub] * np.sqrt(max(2, n))
            else:
                X_v = X[:, c_sl] * g_m[c_sl][None, :]
                p_eff = X_v.shape[1]
                r_int = rng.integers(0, 6, size=(p_eff, d_target), dtype=np.int8)
                scale_jl = np.sqrt(3.0 / d_target)
                R_jl = np.where(r_int == 0, -scale_jl, np.where(r_int == 5, scale_jl, 0.0))
                Z_jl = X_v @ R_jl
                sd_jl = max(float(np.std(Z_jl)), 1e-8)
                Z_view = Z_jl + rng.normal(0.0, 0.06 * sd_jl, size=Z_jl.shape)
            if keep_c is None and vf != "noise_jl":
                full_svd_cache[cache_key] = Z_view

        K_m = int(k_target) if (k_regime == "fixed_k" and k_target is not None) else int(2 + (m % max(1, k_max - 1)))
        K_m = min(K_m, max(2, S_m.size - 1))

        Z_sub = Z_view[S_m]
        Z_anc = Z_view[anc_idx]
        sub_seed = int(rng.integers(0, 2**31 - 1))
        try:
            if learner == "kmeans":
                sw = downweight_outliers[S_m] if downweight_outliers is not None else None
                y_sub = KMeans(n_clusters=K_m, init="k-means++", n_init=3, max_iter=50, random_state=sub_seed).fit_predict(
                    Z_sub, sample_weight=sw
                )
            elif learner == "agglom":
                metric = "cosine" if vf == "cosine_rmt" else "euclidean"
                y_sub = _anchor_agglom(Z_sub, Z_anc, K_m, metric=metric)
            elif learner == "spectral_knn":
                y_sub = _anchor_spectral_knn(Z_sub, Z_anc, K_m, sub_seed)
            else:
                d_gmm = min(Z_sub.shape[1], 16)
                y_sub = GaussianMixture(
                    n_components=K_m, covariance_type="diag", n_init=1, max_iter=40, reg_covar=1e-4, random_state=sub_seed
                ).fit_predict(Z_sub[:, :d_gmm])
        except Exception:
            y_sub = KMeans(n_clusters=K_m, n_init=3, max_iter=50, random_state=sub_seed).fit_predict(Z_sub)

        y_sub = np.asarray(y_sub, dtype=np.int64)
        uniq_sub = np.unique(y_sub)
        if uniq_sub.size < 2:
            continue

        y_full, margin_oob = _predict_oob(Z_view, S_m, O_m, y_sub)
        sil_view = _silhouette_01_fast(Z_sub, y_sub, seed=sub_seed)

        # Store n x m bipartite co-association B_m and mask M_m_anc (NO n x n matrices!)
        in_flag = np.zeros(n, dtype=bool)
        in_flag[S_m] = True
        anc_in = in_flag[anc_idx]
        M_anc = (in_flag[:, None] & anc_in[None, :]).astype(np.float32)
        B_anc = ((y_full[:, None] == y_full[anc_idx][None, :]).astype(np.float32)) * M_anc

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
                A_sub=B_anc,
                M_sub=M_anc,
            )
        )

    if not candidates:
        km = KMeans(n_clusters=max(2, k_target or 2), n_init=4, max_iter=50, random_state=seed).fit_predict(spec.Z_sig)
        S_all = np.arange(n, dtype=np.int64)
        B0 = (km[:, None] == km[anc_idx][None, :]).astype(np.float32)
        M0 = np.ones((n, m_anc), dtype=np.float32)
        candidates = [
            BaseViewPartition(
                y_sub=km, y_full_oob=km, S_m=S_all, O_m=np.empty(0, dtype=np.int64),
                margin_oob=np.empty(0, dtype=np.float64), k_eff=int(np.unique(km).size),
                view_family="fallback", learner="kmeans", sil_view=_silhouette_01_fast(spec.Z_sig, km, seed=seed),
                A_sub=B0, M_sub=M0,
            )
        ]

    candidates.sort(key=lambda c: c.sil_view, reverse=True)
    active: list[BaseViewPartition] = []
    # Check duplicate ARI on a deterministic subset of <= 1,500 indices for O(1) cost
    chk_idx = rng.choice(n, size=min(n, 1500), replace=False) if n > 1500 else np.arange(n, dtype=np.int64)
    for cand in candidates:
        is_dup = False
        for kept in active:
            if cand.view_family == kept.view_family and cand.learner == kept.learner:
                if adjusted_rand_score(cand.y_full_oob[chk_idx], kept.y_full_oob[chk_idx]) > 0.94:
                    is_dup = True
                    break
        if not is_dup:
            active.append(cand)
        if len(active) >= max_active:
            break

    M = len(active)
    tot_M = np.zeros((n, m_anc), dtype=np.float64)
    tot_MA = np.zeros((n, m_anc), dtype=np.float64)
    for p_item in active:
        tot_M += p_item.M_sub
        tot_MA += p_item.M_sub * p_item.A_sub

    # Fast LOO ECI using chunked overlap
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

    return EnsemblePool(
        partitions=active,
        eci=eci_list,
        tot_MA=tot_MA,
        tot_M=tot_M,
        ari_matrix=np.eye(M, dtype=np.float64),
    )


def append_dms_views_anchor(
    pool: EnsemblePool,
    X_win: np.ndarray,
    w_feat: np.ndarray,
    rank_score: np.ndarray,
    anc_idx: np.ndarray,
    *,
    k_use: int,
    k_regime: str = "fixed_k",
    seed: int,
    top_spear_cap: int = 1500,
    knn_k_frac: float = 0.06,
) -> None:
    """Append O(n * m) Nystrom/bipartite non-Euclidean Cosine & Spearman spectral views."""
    n, p = X_win.shape
    m_anc = anc_idx.size
    X_screened = X_win * w_feat[None, :]
    max_dims = min(m_anc, max(16, k_use + 8))

    # Cosine / Pearson distance to m anchors (n x m)
    Xc = (X_screened - X_screened.mean(axis=1, keepdims=True)) if p >= 15 else X_screened
    Xn = Xc / np.maximum(np.linalg.norm(Xc, axis=1, keepdims=True), 1e-12)
    D_cos_nm = np.clip(1.0 - np.clip(Xn @ Xn[anc_idx].T, -1.0, 1.0), 0.0, 2.0)

    # Spearman distance to m anchors (n x m)
    if p > top_spear_cap:
        top_idx = np.sort(np.argsort(rank_score)[::-1][:top_spear_cap])
        X_top = X_win[:, top_idx] * w_feat[top_idx][None, :]
    else:
        X_top = X_screened
    p_top = X_top.shape[1]
    if p_top >= 15:
        Xr = fast_rankdata_cols(X_top.T).T
        Xrc = Xr - np.mean(Xr, axis=1, keepdims=True)
        Xrn = Xrc / np.maximum(np.linalg.norm(Xrc, axis=1, keepdims=True), 1e-12)
        D_spear_nm = np.clip(1.0 - np.clip(Xrn @ Xrn[anc_idx].T, -1.0, 1.0), 0.0, 2.0)
    else:
        X_colrank = fast_rankdata_cols(X_top) / float(n)
        D_spear_nm = cdist(X_colrank, X_colrank[anc_idx], metric="euclidean")

    # Bipartite RBF spectral embeddings
    B_cos = np.exp(-D_cos_nm / (float(np.max(D_cos_nm)) + 1e-12))
    B_spear = np.exp(-D_spear_nm / (float(np.max(D_spear_nm)) + 1e-12))
    U_cos, _ = _bipartite_eig_from_affinity(B_cos, max_dims=max_dims + 1)
    U_spear, _ = _bipartite_eig_from_affinity(B_spear, max_dims=max_dims + 1)

    # Bipartite self-tuning mutual-kNN Cosine embedding
    k_loc_n = min(m_anc - 1, max(3, int(round(knn_k_frac * m_anc))))
    k_loc_a = min(n - 1, max(3, int(round(knn_k_frac * min(n, 400)))))
    sig_n = np.maximum(np.partition(D_cos_nm, kth=k_loc_n, axis=1)[:, k_loc_n], 1e-6)
    sig_a = np.maximum(np.partition(D_cos_nm, kth=k_loc_a, axis=0)[k_loc_a, :], 1e-6)
    k_b = min(m_anc, max(6, int(round(knn_k_frac * m_anc * 1.5))))
    top_a = np.argpartition(D_cos_nm, kth=k_b - 1, axis=1)[:, :k_b]
    B_knn = np.full((n, m_anc), 1e-6, dtype=np.float64)
    rows = np.arange(n)[:, None]
    B_knn[rows, top_a] = np.exp(-(D_cos_nm[rows, top_a] ** 2) / np.maximum(sig_n[:, None] * sig_a[top_a], 1e-12))
    U_knn, _ = _bipartite_eig_from_affinity(B_knn, max_dims=max_dims)

    spec_bank = {
        "glap_cos": U_cos[:, 1 : max_dims + 1],
        "glap_spear": U_spear[:, 1 : max_dims + 1],
        "knn_cos": U_knn[:, :max_dims],
    }

    d_mid = min(max_dims, max(k_use + 3, 10))
    d_hi = min(max_dims, max(d_mid + 2, 16))
    d_k = min(max_dims, max(2, k_use))
    d_k2 = min(max_dims, max(k_use + 2, 4))

    S_all = np.arange(n, dtype=np.int64)
    O_empty = np.empty(0, dtype=np.int64)
    M_full = np.ones((n, m_anc), dtype=np.float32)

    spec_specs = (
        ("glap_cos", "specdual_glap_cos", d_mid, False),
        ("glap_cos", "specdual_glap_cos", d_hi, False),
        ("glap_spear", "specdual_glap_spear", d_mid, False),
        ("glap_spear", "specdual_glap_spear", d_hi, False),
        ("knn_cos", "specdual_knn_cos", d_k, True),
        ("knn_cos", "specdual_knn_cos", d_k2, False),
    )

    k_max_unk = min(14, max(2, m_anc - 1))
    unk_k_cycle = (2, 3, 4, min(k_max_unk, max(2, k_use)), 5, min(k_max_unk, max(6, k_use)))

    for v_idx, (bank_key, fam_name, d_req, row_norm) in enumerate(spec_specs):
        k_v = k_use if k_regime == "fixed_k" else min(max(2, unk_k_cycle[v_idx]), max(2, m_anc - 1))
        Z = spec_bank[bank_key]
        d_take = min(d_req if k_regime == "fixed_k" else max(k_v + 2, d_req if v_idx < 4 else k_v), Z.shape[1])
        Zd = Z[:, :d_take]
        if row_norm:
            rn = np.linalg.norm(Zd, axis=1, keepdims=True)
            Zd = np.where(rn > 1e-12, Zd / np.maximum(rn, 1e-12), Zd)
        lbl = KMeans(
            n_clusters=k_v,
            n_init=3,
            max_iter=50,
            random_state=seed + 101 + 17 * v_idx + d_req,
        ).fit_predict(Zd).astype(np.int64)

        B_full = (lbl[:, None] == lbl[anc_idx][None, :]).astype(np.float32)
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
                A_sub=B_full,
                M_sub=M_full,
            )
        )
        pool.eci.append(eci_dict)
        pool.tot_MA += B_full
        pool.tot_M += M_full


def compute_anchor_oob_switching(
    pool: EnsemblePool,
    n: int,
    anc_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """O(M * n * m) vectorized LOO local reliability & OOB switching on n x m float32 anchor matrices."""
    M = len(pool.partitions)
    m_anc = anc_idx.size
    q_loc_mat = np.full((M, n), 0.5, dtype=np.float64)
    switch_sum = np.zeros(n, dtype=np.float64)
    switch_cnt = np.zeros(n, dtype=np.int64)
    margin_sum = np.zeros(n, dtype=np.float64)
    margin_cnt = np.zeros(n, dtype=np.int64)

    tot_MA32 = pool.tot_MA.astype(np.float32, copy=False)
    tot_M32 = pool.tot_M.astype(np.float32, copy=False)
    buf = np.empty((n, m_anc), dtype=np.float32)

    for m_idx, p_item in enumerate(pool.partitions):
        B_m = p_item.A_sub
        M_m = p_item.M_sub
        D_loo = tot_M32 - M_m
        np.maximum(D_loo, 0.0, out=D_loo)
        np.multiply(M_m, B_m, out=buf)
        np.subtract(tot_MA32, buf, out=buf)
        B_loo = np.divide(buf, D_loo, out=np.full((n, m_anc), 0.5, dtype=np.float32), where=D_loo > 0)

        in_mask = np.zeros(n, dtype=bool)
        in_mask[p_item.S_m] = True
        anc_in = in_mask[anc_idx]

        uniq_c, cnts = np.unique(p_item.y_sub, return_counts=True)
        singleton_c = uniq_c[cnts < 2]
        is_singleton_sub = (
            np.isin(p_item.y_sub, singleton_c) if singleton_c.size > 0 else np.zeros(p_item.S_m.size, dtype=bool)
        )

        col_ok = anc_in[None, :] & (D_loo > 0)
        cnt_ok = np.sum(col_ok, axis=1)
        np.subtract(B_m, B_loo, out=buf)
        np.abs(buf, out=buf)
        buf *= col_ok
        diff_sum = np.sum(buf, axis=1, dtype=np.float64)
        q_vec = np.where(cnt_ok > 0, 1.0 - diff_sum / np.maximum(cnt_ok, 1), 0.50)
        q_loc_mat[m_idx, p_item.S_m] = np.where(is_singleton_sub, 0.12, q_vec[p_item.S_m])

        if p_item.O_m.size > 0:
            y_o = p_item.y_full_oob[p_item.O_m]
            y_a = p_item.y_full_oob[anc_idx]
            B_oob = (y_o[:, None] == y_a[None, :]).astype(np.float32)
            ok_oob = anc_in[None, :] & (D_loo[p_item.O_m] > 0)
            cnt_oob = np.sum(ok_oob, axis=1)
            dis_oob = np.sum(np.abs(B_oob - B_loo[p_item.O_m]) * ok_oob, axis=1, dtype=np.float64)
            valid_o = cnt_oob > 0
            idx_v = p_item.O_m[valid_o]
            switch_sum[idx_v] += dis_oob[valid_o] / cnt_oob[valid_o]
            switch_cnt[idx_v] += 1
            margin_sum[p_item.O_m] += p_item.margin_oob
            margin_cnt[p_item.O_m] += 1

    p_switch = np.where(switch_cnt > 0, switch_sum / np.maximum(switch_cnt, 1), 1.0 - np.mean(q_loc_mat, axis=0))
    mean_margin = np.where(margin_cnt > 0, margin_sum / np.maximum(margin_cnt, 1), 0.50)
    return q_loc_mat, np.clip(p_switch, 0.0, 1.0), np.clip(mean_margin, 0.0, 1.0)


def anchor_gls_and_extract(
    pool: EnsemblePool,
    spec: SpectralSummary,
    anc_idx: np.ndarray,
    B_knn_prior: np.ndarray,
    rho_mat: np.ndarray,
    b_m: np.ndarray,
    E_mat: np.ndarray,
    *,
    k_regime: str,
    k_target: int | None,
    seed: int,
    use_gls: bool = True,
    fast_gls_gate: bool = True,
) -> tuple[np.ndarray, int, float, np.ndarray, np.ndarray, str]:
    """Build O(n * m) debiased GLS bipartite consensus B_H and extract clusters via Nystrom/SVD."""
    n = spec.X_proc.shape[0]
    m_anc = anc_idx.size
    M = len(pool.partitions)

    rng = np.random.Generator(np.random.PCG64(seed + 7))
    n_pairs = min(6000, n * m_anc)
    ri = rng.integers(0, n, size=n_pairs)
    ai = rng.integers(0, m_anc, size=n_pairs)

    T_sample = np.zeros((M, n_pairs), dtype=np.float64)
    M_sample = np.zeros((M, n_pairs), dtype=np.float64)
    for m_idx, p_item in enumerate(pool.partitions):
        kap = rho_mat[m_idx, ri] * rho_mat[m_idx, anc_idx[ai]]
        gam = (1.0 - kap) * b_m[m_idx]
        T_sample[m_idx] = np.clip((p_item.A_sub[ri, ai].astype(np.float64) - gam) / np.maximum(kap, 1e-4), -0.25, 1.25)
        M_sample[m_idx] = p_item.M_sub[ri, ai].astype(np.float64)

    # Correlated-GLS weights downweight redundant/correlated views, while the 0.30-power
    # inverse cluster-size factor protects minority classes in the bipartite consensus.
    w_gls, gls_mode = solve_gls_weights(
        T_sample, M_sample, use_gls=use_gls, fast_gls_gate=fast_gls_gate, b_m=b_m, k_regime=k_regime
    )

    num = np.zeros((n, m_anc), dtype=np.float32)
    den = np.zeros((n, m_anc), dtype=np.float32)
    t_buf = np.empty((n, m_anc), dtype=np.float32)
    p_buf = np.empty((n, m_anc), dtype=np.float32)
    k_buf = np.empty((n, m_anc), dtype=np.float32)

    for m_idx, p_item in enumerate(pool.partitions):
        B_m = p_item.A_sub.astype(np.float32, copy=False)
        M_m = p_item.M_sub.astype(np.float32, copy=False)
        rho_n = rho_mat[m_idx].astype(np.float32)
        rho_a = rho_n[anc_idx]
        np.outer(rho_n, rho_a, out=k_buf)
        bm32 = np.float32(b_m[m_idx])
        # gamma = (1 - kappa) * b_m; T_deb = clip((B_m - gamma) / max(kappa, 1e-4), -0.25, 1.25)
        np.subtract(1.0, k_buf, out=t_buf)
        t_buf *= bm32
        np.subtract(B_m, t_buf, out=t_buf)
        np.maximum(k_buf, np.float32(1e-4), out=p_buf)
        t_buf /= p_buf
        np.clip(t_buf, np.float32(-0.25), np.float32(1.25), out=t_buf)

        size_w = np.ones(n, dtype=np.float32)
        uniq_c, cnts = np.unique(p_item.y_sub, return_counts=True)
        mean_sz = max(1.0, float(np.mean(cnts)))
        max_lbl = max(int(np.max(p_item.y_sub)), 0)
        sz_lut = np.ones(max_lbl + 1, dtype=np.float32)
        for c, cnt in zip(uniq_c, cnts):
            sz_lut[int(c)] = np.float32(np.clip((mean_sz / max(2.0, float(cnt))) ** 0.30, 0.70, 2.0))
        size_w[p_item.S_m] = sz_lut[p_item.y_sub]

        E_n = np.sqrt(np.maximum(E_mat[m_idx].astype(np.float32) * size_w, 1e-8))
        E_a = E_n[anc_idx]
        np.outer(E_n, E_a, out=p_buf)
        p_buf *= k_buf
        p_buf *= M_m
        p_buf *= np.float32(max(w_gls[m_idx], 1e-4))
        den += p_buf
        p_buf *= t_buf
        num += p_buf

    tau_0 = np.float32(max(1e-4, 0.04 * float(np.median(den[ri, ai]))))
    B_H = np.clip((num + tau_0 * B_knn_prior.astype(np.float32, copy=False)) / (den + tau_0), 0.0, 1.0).astype(
        np.float64
    )

    # Sparse top-k_b bipartite spectral extraction
    k_b = min(m_anc, max(12, int(np.ceil(2.0 * np.log2(max(4, n)))) + 2))
    top_a = np.argpartition(-B_H, kth=k_b - 1, axis=1)[:, :k_b]
    B_sp = np.zeros_like(B_H)
    rows = np.arange(n)[:, None]
    B_sp[rows, top_a] = B_H[rows, top_a]
    # Ensure every anchor has at least top-2 connected samples
    top_s_per_a = np.argpartition(-B_H, kth=1, axis=0)[:2, :]
    cols_a = np.arange(m_anc)[None, :]
    B_sp[top_s_per_a, cols_a] = np.maximum(B_sp[top_s_per_a, cols_a], B_H[top_s_per_a, cols_a])

    k_max = min(20, max(10, int(np.ceil(0.5 * np.sqrt(n)))), max(2, m_anc - 1))
    k_need = min(m_anc, (k_target if (k_regime == "fixed_k" and k_target is not None) else k_max) + 1)

    evecs, s2 = _bipartite_eig_from_affinity(B_sp, max_dims=k_need)
    evals_L = np.clip(1.0 - s2, 0.0, 2.0)

    # Anchor-level linkage dendrograms (m x m, < 2ms!)
    H_anc = 0.5 * (B_H[anc_idx, :] + B_H[anc_idx, :].T)
    np.fill_diagonal(H_anc, 1.0)
    D_anc = np.clip(1.0 - H_anc, 0.0, 1.0)
    np.fill_diagonal(D_anc, 0.0)
    D_cond = squareform(D_anc, checks=False)
    Z_avg = linkage(D_cond, method="average")
    Z_comp = linkage(D_cond, method="complete")
    best_anchor_per_sample = np.argmax(B_H, axis=1)

    def _spectral_km(K_val: int, s_val: int, n_init: int = 5) -> np.ndarray:
        U_k = evecs[:, : min(K_val, evecs.shape[1])]
        norms = np.linalg.norm(U_k, axis=1, keepdims=True)
        emb = np.divide(U_k, norms, out=np.zeros_like(U_k), where=norms > 1e-12)
        return KMeans(n_clusters=K_val, init="k-means++", n_init=n_init, max_iter=50, random_state=s_val).fit_predict(emb)

    ss_sil = min(n, 450)
    B_rn = B_H / np.maximum(np.linalg.norm(B_H, axis=1, keepdims=True), 1e-12)
    sil_idx = rng.choice(n, size=ss_sil, replace=False) if n > ss_sil else np.arange(n, dtype=np.int64)
    D_sil_sub = np.clip(1.0 - B_rn[sil_idx] @ B_rn[sil_idx].T, 0.0, 1.0)
    np.fill_diagonal(D_sil_sub, 0.0)

    def _best_extractor_for_k(K_val: int, s_val: int, n_init: int = 5) -> np.ndarray:
        y_spec = _spectral_km(K_val, s_val, n_init=n_init)
        y_anc_avg = (fcluster(Z_avg, t=K_val, criterion="maxclust").astype(np.int64) - 1)[best_anchor_per_sample]
        y_anc_comp = (fcluster(Z_comp, t=K_val, criterion="maxclust").astype(np.int64) - 1)[best_anchor_per_sample]
        best_y = y_spec
        best_crit = -np.inf
        for yc in (y_spec, y_anc_avg, y_anc_comp):
            uniq_y, cnts_y = np.unique(yc, return_counts=True)
            if uniq_y.size < 2 or (np.any(cnts_y < 2) and n >= 2 * K_val):
                continue
            wanmi = _wanmi_fast(yc, pool, w_gls)
            yc_sub = yc[sil_idx]
            if np.unique(yc_sub).size >= 2 and np.unique(yc_sub).size < sil_idx.size:
                try:
                    sil_h = 0.5 * (1.0 + float(silhouette_score(D_sil_sub, yc_sub, metric="precomputed")))
                except Exception:
                    sil_h = 0.0
            else:
                sil_h = 0.0
            crit = 0.70 * wanmi + 0.30 * sil_h
            if crit > best_crit:
                best_crit = crit
                best_y = yc
        return best_y

    # Fast O(n * r) PC-normal null ratio on subsampled rows
    def _null_ratio(labels: np.ndarray) -> float:
        uniq = np.unique(labels)
        k_u = int(uniq.size)
        if k_u < 2 or k_u >= n:
            return 0.0
        sub_i = rng.choice(n, size=min(n, 600), replace=False) if n > 600 else np.arange(n, dtype=np.int64)
        Zs = spec.Z_sig[sub_i]
        ls = labels[sub_i]
        if np.unique(ls).size < 2:
            return 0.0
        try:
            sil_obs = max(0.0, float(silhouette_score(Zs, ls)))
        except Exception:
            return 0.0
        stds = np.std(Zs, axis=0)
        null_sils = []
        for b in range(3):
            Zn = rng.normal(0.0, stds, size=Zs.shape)
            yn = KMeans(n_clusters=k_u, n_init=2, max_iter=40, random_state=seed + 50 + b).fit_predict(Zn)
            try:
                null_sils.append(max(0.0, float(silhouette_score(Zn, yn))))
            except Exception:
                null_sils.append(0.0)
        return float(sil_obs / max(float(np.mean(null_sils)), 0.03))

    if k_regime == "fixed_k":
        assert k_target is not None
        lbl = _best_extractor_for_k(min(k_target, m_anc), seed, n_init=6)
        r_null = _null_ratio(lbl)
        return lbl.astype(np.int64), int(np.unique(lbl).size), r_null, B_H.astype(np.float32), w_gls, gls_mode

    # Unknown-K sweep in O(n * m)
    B_all_sum = np.sum(B_rn, axis=0)
    best_score = -np.inf
    best_k = 2
    for k in range(2, min(k_max, m_anc) + 1):
        U_k = evecs[:, : min(k, evecs.shape[1])]
        norms = np.linalg.norm(U_k, axis=1, keepdims=True)
        emb = np.divide(U_k, norms, out=np.zeros_like(U_k), where=norms > 1e-12)
        cand = KMeans(n_clusters=k, init="k-means++", n_init=3, max_iter=40, random_state=seed + k).fit_predict(emb)
        uniq_c, cnts_c = np.unique(cand, return_counts=True)
        if uniq_c.size < 2 or (np.any(cnts_c < 2) and n >= 2 * k):
            continue

        ps_scores = []
        sub_ps = rng.choice(n, size=min(n, 1600), replace=False) if n > 1600 else np.arange(n, dtype=np.int64)
        emb_ps = emb[sub_ps]
        n_ps = emb_ps.shape[0]
        for b in range(2):
            perm = rng.permutation(n_ps)
            ha, hb = perm[: n_ps // 2], perm[n_ps // 2 :]
            km_a = KMeans(n_clusters=k, n_init=2, max_iter=40, random_state=seed + 100 * k + b).fit(emb_ps[ha])
            ya_on_b = km_a.predict(emb_ps[hb])
            yb = KMeans(n_clusters=k, n_init=2, max_iter=40, random_state=seed + 200 * k + b).fit_predict(emb_ps[hb])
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

        # O(n * m) exact cosine-similarity contrast via B_rn cluster sums
        contrasts = []
        for c, sz in zip(uniq_c, cnts_c):
            if sz < 2 or sz >= n:
                contrasts.append(0.0)
                continue
            sc_vec = np.sum(B_rn[cand == c], axis=0)
            sum_in = float(np.dot(sc_vec, sc_vec)) - float(sz)
            sum_out = float(np.dot(sc_vec, B_all_sum - sc_vec))
            mu_in = sum_in / float(sz * (sz - 1))
            mu_out = sum_out / float(sz * (n - sz))
            contrasts.append(max(0.0, mu_in - mu_out))
        contrast_val = float(np.mean(contrasts)) if contrasts else 0.0

        try:
            sil_val = 0.5 * (1.0 + float(silhouette_score(emb, cand, sample_size=ss_sil, random_state=seed + k)))
        except Exception:
            sil_val = 0.0

        gap = 0.0
        if k < evals_L.size:
            gap = max(0.0, float(evals_L[k] - evals_L[k - 1])) / max(float(evals_L[k]), 1e-8)

        parsimony = 0.08 * float(k - 2) / max(3.0, float(np.sqrt(n)))
        score_k = 0.45 * ps_val + 0.25 * contrast_val + 0.25 * sil_val + 0.10 * min(1.0, gap) - parsimony
        if score_k > best_score:
            best_score, best_k = score_k, k

    best_lbl = _best_extractor_for_k(best_k, seed + best_k, n_init=5)
    r_null = _null_ratio(best_lbl)
    return best_lbl.astype(np.int64), best_k, r_null, B_H.astype(np.float32), w_gls, gls_mode
