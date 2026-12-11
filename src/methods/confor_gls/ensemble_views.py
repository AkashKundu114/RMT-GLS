"""Diversity-structured multi-metric & multi-learner base ensemble with OOB tracking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.linalg import eigh
from scipy.spatial.distance import cdist
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture

from .spectral_core import SpectralSummary, _exact_thin_svd

KRegime = Literal["fixed_k", "unknown_k"]


@dataclass
class BaseViewPartition:
    """Single base-view partition with in-bag/out-of-bag tracking and co-association matrices."""

    y_sub: np.ndarray         # Cluster labels on S_m (len = |S_m|)
    y_full_oob: np.ndarray    # Full n-length partition using OOB nearest-centroid prediction
    S_m: np.ndarray           # Sorted in-bag indices
    O_m: np.ndarray           # Sorted out-of-bag indices
    margin_oob: np.ndarray    # OOB confidence margins (len = |O_m|)
    k_eff: int
    view_family: str
    learner: str
    sil_view: float
    A_sub: np.ndarray         # Binary co-association (n, n) float64
    M_sub: np.ndarray         # Observation mask (n, n) float64


@dataclass
class EnsemblePool:
    """Diversity-pruned ensemble of base partitions, LOO ECI reliability, and pairwise ARI."""

    partitions: list[BaseViewPartition]
    eci: list[dict[int, float]]        # E[m][cluster_c]
    tot_MA: np.ndarray                 # Sum_{t} M_t * A_t (n, n)
    tot_M: np.ndarray                  # Sum_{t} M_t (n, n)
    ari_matrix: np.ndarray             # Pairwise shared-sample ARI (M, M)


def _silhouette_01(Z: np.ndarray, labels: np.ndarray) -> float:
    """Compute silhouette score rescaled to [0, 1], returning 0.0 for degenerate partitions."""
    uniq = np.unique(labels)
    if uniq.size < 2 or uniq.size >= Z.shape[0]:
        return 0.0
    try:
        return float(0.5 * (1.0 + silhouette_score(Z, labels)))
    except Exception:
        return 0.0


def _fit_spectral_knn(Z: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Fit self-tuning k-NN normalized spectral clustering on view coordinates Z."""
    n = Z.shape[0]
    k_eff = min(k, n - 1)
    if k_eff < 2:
        return np.zeros(n, dtype=np.int64)
    dists = cdist(Z, Z, metric="euclidean")
    np.fill_diagonal(dists, np.inf)
    k_nn = min(n - 1, max(4, min(16, int(np.ceil(1.6 * np.log2(max(4, n)))))))
    sorted_d = np.sort(dists, axis=1)
    sig = np.maximum(sorted_d[:, min(n - 2, max(2, k_nn // 2))], 1e-8)
    order = np.argsort(dists, axis=1)
    W = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        nbrs = order[i, :k_nn]
        W[i, nbrs] = np.exp(-(dists[i, nbrs] ** 2) / (sig[i] * sig[nbrs]))
    W = np.maximum(W, W.T)
    np.fill_diagonal(W, 0.0)
    deg = np.sum(W, axis=1)
    inv_sqrt = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    L_sym = np.eye(n) - W * (inv_sqrt[:, None] * inv_sqrt[None, :])
    L_sym = 0.5 * (L_sym + L_sym.T)
    _, evecs = eigh(L_sym, subset_by_index=[0, min(n - 1, k_eff) - 1])
    norms = np.linalg.norm(evecs, axis=1, keepdims=True)
    emb = np.divide(evecs, norms, out=np.zeros_like(evecs), where=norms > 1e-12)
    return KMeans(n_clusters=k_eff, init="k-means++", n_init=10, random_state=seed).fit_predict(emb)


def _predict_oob(Z: np.ndarray, S_m: np.ndarray, O_m: np.ndarray, y_sub: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Predict out-of-bag cluster labels via nearest in-bag centroid and compute confidence margins."""
    n = Z.shape[0]
    y_full = np.empty(n, dtype=np.int64)
    y_full[S_m] = y_sub
    if O_m.size == 0:
        return y_full, np.empty(0, dtype=np.float64)

    uniq = np.unique(y_sub)
    centroids = np.vstack([np.mean(Z[S_m][y_sub == c], axis=0) for c in uniq])
    d_in = cdist(Z[S_m], centroids)
    min_d_in = np.min(d_in, axis=1)
    sig2 = max(float(np.median(min_d_in**2) / max(1, Z.shape[1])), 1e-10)

    d_oob = cdist(Z[O_m], centroids)
    order_oob = np.argsort(d_oob, axis=1)
    nearest_idx = order_oob[:, 0]
    y_oob = uniq[nearest_idx]
    y_full[O_m] = y_oob

    d1 = d_oob[np.arange(O_m.size), order_oob[:, 0]]
    d2 = d_oob[np.arange(O_m.size), order_oob[:, 1]] if uniq.size >= 2 else d1
    rel_d = np.divide(d2 - d1, d1 + d2, out=np.zeros_like(d1, dtype=np.float64), where=(d1 + d2) > 1e-12)
    # Softmax posterior margin
    logits = -(d_oob**2) / (2.0 * max(1, Z.shape[1]) * sig2)
    logits -= np.max(logits, axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= np.sum(probs, axis=1, keepdims=True)
    p_sorted = np.sort(probs, axis=1)[:, ::-1]
    p_margin = p_sorted[:, 0] - (p_sorted[:, 1] if uniq.size >= 2 else 0.0)
    margin = np.clip(np.maximum(p_margin, rel_d), 0.0, 1.0)
    return y_full, margin


def build_diverse_ensemble(
    spec: SpectralSummary,
    *,
    k_regime: KRegime,
    k_target: int | None,
    seed: int = 42,
    n_cand: int = 24,
    max_active: int = 20,
    include_whitened_views: bool = True,
    downweight_outliers: np.ndarray | None = None,
) -> EnsemblePool:
    """Build diversity-pruned multi-metric/multi-learner ensemble with OOB tracking & LOO ECI."""
    X = spec.X_proc
    X_rk = spec.X_rank
    n, p = X.shape
    rng = np.random.Generator(np.random.PCG64(seed))

    k_max = min(26, max(15, int(np.ceil(1.5 * np.sqrt(n)))), max(2, n - 2))
    thetas = (0.15, 0.25, 0.35, 0.45, 0.55, 0.65)
    view_families = (
        ("euclid_rmt", "cosine_rmt", "spearman_rmt", "corr_unweighted", "whitened_rmt", "noise_jl")
        if include_whitened_views
        else ("euclid_rmt", "cosine_rmt", "spearman_rmt", "noise_jl")
    )
    learners = ("kmeans", "agglom", "spectral_knn", "gmm_diag")

    candidates: list[BaseViewPartition] = []
    d_target = max(1, min(32, max(4, spec.r_sig + 4), max(1, n - 2), p))
    full_svd_cache: dict[tuple[str, float], np.ndarray] = {}

    # Precompute SC3-inspired unweighted Pearson & Spearman sample-correlation eigenvectors on full X / X_rank
    corr_evec_cache: dict[int, np.ndarray] = {}
    if include_whitened_views and n >= 12:
        Xc_all = X - np.mean(X, axis=0, keepdims=True)
        norms_x = np.maximum(np.linalg.norm(Xc_all, axis=1, keepdims=True), 1e-12)
        Xp = Xc_all / norms_x
        S_pear = np.clip(Xp @ Xp.T, -1.0, 1.0)
        Xr_c = X_rk - np.mean(X_rk, axis=0, keepdims=True)
        norms_r = np.maximum(np.linalg.norm(Xr_c, axis=1, keepdims=True), 1e-12)
        Xrp = Xr_c / norms_r
        S_spear = np.clip(Xrp @ Xrp.T, -1.0, 1.0)
        d_corr = min(n - 2, max(4, min(20, int(np.ceil(0.07 * n)))))
        _, U_pear = eigh(0.5 * (S_pear + S_pear.T), subset_by_index=[max(0, n - d_corr), n - 1])
        _, U_spear = eigh(0.5 * (S_spear + S_spear.T), subset_by_index=[max(0, n - d_corr), n - 1])
        corr_evec_cache[0] = U_pear[:, ::-1]
        corr_evec_cache[1] = U_spear[:, ::-1]

    for m in range(n_cand):
        theta_m = thetas[m % len(thetas)]
        g_m = 1.0 / (1.0 + np.exp(-np.clip((spec.s_prior - theta_m) / 0.15, -40.0, 40.0)))
        vf = view_families[m % len(view_families)]
        learner = learners[(m // len(view_families)) % len(learners)]

        # 75% of views use 80/20 OOB splits so every sample falls out-of-bag multiple times for LOO instability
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
                Uv, sv, _ = _exact_thin_svd(X_vc, max_rank=d_target)
                Z_view = Uv * sv[None, :]
            elif vf == "cosine_rmt":
                X_v = X[:, c_sl] * g_m[c_sl][None, :]
                norms = np.maximum(np.linalg.norm(X_v, axis=1, keepdims=True), 1e-12)
                X_vn = X_v / norms
                X_vnc = X_vn - np.mean(X_vn, axis=0, keepdims=True)
                Uv, sv, _ = _exact_thin_svd(X_vnc, max_rank=d_target)
                Z_view = Uv * sv[None, :]
            elif vf == "spearman_rmt":
                X_v = X_rk[:, c_sl] * g_m[c_sl][None, :]
                X_vc = X_v - np.mean(X_v, axis=0, keepdims=True)
                Uv, sv, _ = _exact_thin_svd(X_vc, max_rank=d_target)
                Z_view = Uv * sv[None, :]
            elif vf == "whitened_rmt":
                k_w = min(max(4, min(spec.r_sig + 4, 24)), spec.sigma_full.size)
                X_v = X[:, c_sl] * g_m[c_sl][None, :]
                X_vc = X_v - np.mean(X_v, axis=0, keepdims=True)
                Uv, _, _ = _exact_thin_svd(X_vc, max_rank=k_w)
                Z_view = Uv * np.sqrt(max(2, n))
            elif vf == "corr_unweighted":
                U_c = corr_evec_cache.get(m % 2, spec.U_white)
                d_sub = max(3, min(U_c.shape[1], int(np.ceil((0.04 + 0.015 * (m % 3)) * n))))
                Z_view = U_c[:, :d_sub] * np.sqrt(max(2, n))
            else:  # Fast Achlioptas sparse projection via integers(0, 6) mapping {0:-sqrt(3/d), 5:+sqrt(3/d)}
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
        sub_seed = int(rng.integers(0, 2**31 - 1))
        try:
            if learner == "kmeans":
                sw = downweight_outliers[S_m] if downweight_outliers is not None else None
                y_sub = KMeans(n_clusters=K_m, init="k-means++", n_init=8, random_state=sub_seed).fit_predict(
                    Z_sub, sample_weight=sw
                )
            elif learner == "agglom":
                link = "average" if vf == "cosine_rmt" else "ward"
                metric = "cosine" if vf == "cosine_rmt" else "euclidean"
                y_sub = AgglomerativeClustering(n_clusters=K_m, linkage=link, metric=metric).fit_predict(Z_sub)
            elif learner == "spectral_knn":
                y_sub = _fit_spectral_knn(Z_sub, K_m, sub_seed)
            else:  # gmm_diag on top min(16, d) coords
                d_gmm = min(Z_sub.shape[1], 16)
                y_sub = GaussianMixture(
                    n_components=K_m, covariance_type="diag", n_init=3, reg_covar=1e-4, random_state=sub_seed
                ).fit_predict(Z_sub[:, :d_gmm])
        except Exception:
            y_sub = KMeans(n_clusters=K_m, n_init=5, random_state=sub_seed).fit_predict(Z_sub)

        y_sub = np.asarray(y_sub, dtype=np.int64)
        uniq_sub = np.unique(y_sub)
        if uniq_sub.size < 2:
            continue

        y_full, margin_oob = _predict_oob(Z_view, S_m, O_m, y_sub)
        sil_view = _silhouette_01(Z_sub, y_sub)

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
        km = KMeans(n_clusters=max(2, k_target or 2), n_init=10, random_state=seed).fit_predict(spec.Z_sig)
        S_all = np.arange(n, dtype=np.int64)
        A0 = (km[:, None] == km[None, :]).astype(np.float64)
        M0 = np.ones((n, n), dtype=np.float64)
        candidates = [
            BaseViewPartition(
                y_sub=km, y_full_oob=km, S_m=S_all, O_m=np.empty(0, dtype=np.int64),
                margin_oob=np.empty(0, dtype=np.float64), k_eff=int(np.unique(km).size),
                view_family="fallback", learner="kmeans", sil_view=_silhouette_01(spec.Z_sig, km),
                A_sub=A0, M_sub=M0,
            )
        ]

    # Within-family diversity pruning (keep higher sil_view if same view+learner ARI > 0.94)
    candidates.sort(key=lambda c: c.sil_view, reverse=True)
    active: list[BaseViewPartition] = []
    for cand in candidates:
        is_dup = False
        for kept in active:
            if cand.view_family == kept.view_family and cand.learner == kept.learner:
                shared = np.intersect1d(cand.S_m, kept.S_m)
                if shared.size >= 4:
                    # Map back cleanly via y_full_oob[shared] since S_m agrees with y_full_oob on S_m
                    if adjusted_rand_score(cand.y_full_oob[shared], kept.y_full_oob[shared]) > 0.94:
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

    # LOO ECI (Huang et al. 2018): down-weight clusters whose members scatter widely across other views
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

    # Pairwise ARI matrix on shared in-bag points
    ari_mat = np.eye(M, dtype=np.float64)
    for a in range(M):
        for b in range(a + 1, M):
            shared = np.flatnonzero(in_bag_mask[a] & in_bag_mask[b])
            if shared.size >= 4:
                val = adjusted_rand_score(active[a].y_full_oob[shared], active[b].y_full_oob[shared])
                ari_mat[a, b] = ari_mat[b, a] = val

    return EnsemblePool(
        partitions=active,
        eci=eci_list,
        tot_MA=tot_MA,
        tot_M=tot_M,
        ari_matrix=ari_mat,
    )
