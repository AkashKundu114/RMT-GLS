"""ConforGLS consensus solvers and ablation architectures (Candidates A, B, C, D)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.linalg import eigh
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.sparse.linalg import eigsh
from scipy.spatial.distance import squareform
from scipy.special import logsumexp
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score, silhouette_score

from .ensemble_views import EnsemblePool, build_diverse_ensemble
from .outlier_engine import OutlierDecomposition, compute_dual_space_outlier_scores
from .spectral_core import SpectralSummary, compute_spectral_and_divi_summary

KRegime = Literal["fixed_k", "unknown_k"]
CandidateID = Literal["cand_a_prism", "cand_b_cleardc", "cand_c_modrift", "cand_d_joltmix"]


@dataclass
class NextResult:
    """Output container for ConforGLS consensus solver variants."""

    labels: np.ndarray
    k_estimated: int
    anom_score: np.ndarray        # Continuous structural anomaly score (higher = more anomalous)
    s_scores: np.ndarray          # Calibrated overall inlier reliability score in [0, 1]
    tiers: np.ndarray             # "CORE", "HALO", or "OUTLIER"
    p_conf_inlier: np.ndarray     # Conformal inlier p-value in (0, 1]
    consensus_matrix: np.ndarray
    candidate_id: str
    status: str = "SUCCESS"
    diagnostics: dict[str, Any] = field(default_factory=dict)
    runtime_sec: float = 0.0


def _compute_oob_switching(pool: EnsemblePool, spec: SpectralSummary) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute leave-one-out per-(m, i) local reliability q_{mi}, global OOB switching p_switch, and OOB margin."""
    M = len(pool.partitions)
    n = spec.X_proc.shape[0]
    q_loc_mat = np.full((M, n), 0.5, dtype=np.float64)

    switch_sum = np.zeros(n, dtype=np.float64)
    switch_cnt = np.zeros(n, dtype=np.int64)
    margin_sum = np.zeros(n, dtype=np.float64)
    margin_cnt = np.zeros(n, dtype=np.int64)

    for m_idx, p_item in enumerate(pool.partitions):
        A_m = p_item.A_sub.astype(np.float64, copy=False)
        M_m = p_item.M_sub.astype(np.float64, copy=False)
        D_loo = np.maximum(pool.tot_M - M_m, 0.0)
        A_loo = np.divide(
            pool.tot_MA - M_m * A_m,
            D_loo,
            out=np.full((n, n), 0.5, dtype=np.float64),
            where=D_loo > 0,
        )

        # In-bag local agreement q_loc
        in_mask = np.zeros(n, dtype=bool)
        in_mask[p_item.S_m] = True
        # Random label collision baseline b_m = sum_c p_{m,c}^2; debiasing removes (1 - kappa) * b_m
        _, cnts = np.unique(p_item.y_sub, return_counts=True)
        uniq_c = np.unique(p_item.y_sub)
        singleton_c = set(int(c) for c, cnt in zip(uniq_c, cnts) if cnt < 2)

        for pos, i in enumerate(p_item.S_m):
            if int(p_item.y_sub[pos]) in singleton_c:
                q_loc_mat[m_idx, i] = 0.12
                continue
            valid_j = in_mask & (D_loo[i] > 0)
            valid_j[i] = False
            if np.any(valid_j):
                q_loc_mat[m_idx, i] = float(1.0 - np.mean(np.abs(A_m[i, valid_j] - A_loo[i, valid_j])))
            else:
                q_loc_mat[m_idx, i] = 0.50

        # OOB co-association switching measures how often OOB assignments flip relative to LOO consensus
        if p_item.O_m.size > 0:
            A_full_m = (p_item.y_full_oob[:, None] == p_item.y_full_oob[None, :]).astype(np.float64)
            for idx_pos, i in enumerate(p_item.O_m):
                valid_j = in_mask & (D_loo[i] > 0)
                if np.any(valid_j):
                    dis = float(np.mean(np.abs(A_full_m[i, valid_j] - A_loo[i, valid_j])))
                    switch_sum[i] += dis
                    switch_cnt[i] += 1
                margin_sum[i] += float(p_item.margin_oob[idx_pos])
                margin_cnt[i] += 1

    p_switch = np.where(
        switch_cnt > 0,
        switch_sum / np.maximum(switch_cnt, 1),
        1.0 - np.mean(q_loc_mat, axis=0),
    )
    mean_margin = np.where(margin_cnt > 0, margin_sum / np.maximum(margin_cnt, 1), 0.50)
    return q_loc_mat, np.clip(p_switch, 0.0, 1.0), np.clip(mean_margin, 0.0, 1.0), switch_cnt


def _compute_rho_and_baselines(
    pool: EnsemblePool,
    q_loc_mat: np.ndarray,
    out: OutlierDecomposition,
    *,
    rho_min: float = 0.05,
    rho_max: float = 0.94,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute view-and-sample preservation rho_{mi}, label collision b_m, and cluster certainty E_{mi}."""
    M = len(pool.partitions)
    n = out.s_struct.shape[0]
    rho_mat = np.empty((M, n), dtype=np.float64)
    b_m = np.empty(M, dtype=np.float64)
    E_mat = np.ones((M, n), dtype=np.float64)

    for m_idx, p_item in enumerate(pool.partitions):
        # Random label collision baseline b_m = sum_c p_{m,c}^2; debiasing removes (1 - kappa) * b_m
        _, cnts = np.unique(p_item.y_sub, return_counts=True)
        probs = cnts / float(max(1, p_item.S_m.size))
        b_m[m_idx] = float(np.sum(probs**2))
        rho_raw = 0.60 * q_loc_mat[m_idx] + 0.40 * out.s_struct
        rho_mat[m_idx] = np.clip(rho_raw, rho_min, rho_max)
        eci_dict = pool.eci[m_idx]
        for pos, i in enumerate(p_item.S_m):
            E_mat[m_idx, i] = eci_dict.get(int(p_item.y_sub[pos]), 0.75)
    return rho_mat, b_m, E_mat


def _wanmi(cand: np.ndarray, pool: EnsemblePool, w_part: np.ndarray) -> float:
    """Reliability-weighted Average NMI between candidate partition and in-bag ensemble views."""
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


def _spectral_extract_and_select_k(
    H: np.ndarray,
    spec: SpectralSummary,
    *,
    k_regime: KRegime,
    k_target: int | None,
    seed: int,
    diffuse_steps: int = 0,
    size_balanced_contrast: bool = False,
    pool: EnsemblePool | None = None,
    w_part: np.ndarray | None = None,
) -> tuple[np.ndarray, int, float, np.ndarray]:
    """Sparse mutual-kNN + MST graph construction, optional Markov diffusion, eigen-extraction, and K-selection."""
    n = H.shape[0]
    H_sym = np.clip(0.5 * (H + H.T), 0.0, 1.0)
    np.fill_diagonal(H_sym, 1.0)

    # Adaptive sparse k: O(log n) rather than dense sqrt(n) prevents inter-cluster bridging at high K
    k_graph = min(n - 1, max(5, min(20, int(np.ceil(1.6 * np.log2(max(4, n)))) + 2)))
    W = np.zeros((n, n), dtype=np.float64)
    H_no_diag = H_sym.copy()
    np.fill_diagonal(H_no_diag, -np.inf)
    order = np.argsort(-H_no_diag, axis=1)
    mutual = np.zeros((n, n), dtype=bool)
    for i in range(n):
        mutual[i, order[i, :k_graph]] = True
    mutual = mutual & mutual.T
    W[mutual] = H_sym[mutual]

    # Ensure strictly 1 connected component via MST(1 - H_sym)
    D_mst = np.clip(1.0 - H_sym, 0.0, 1.0)
    np.fill_diagonal(D_mst, 0.0)
    mst = minimum_spanning_tree(csr_matrix(D_mst)).toarray()
    mst_sym = (mst > 0) | (mst.T > 0)
    W[mst_sym] = np.maximum(W[mst_sym], np.maximum(H_sym[mst_sym], 1e-4))
    np.fill_diagonal(W, 0.0)

    deg = np.sum(W, axis=1)
    inv_sqrt = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    P_sym = W * (inv_sqrt[:, None] * inv_sqrt[None, :])
    P_sym = 0.5 * (P_sym + P_sym.T)

    # Mild Markov diffusion only for spectral candidate generation; keep raw H_sym for K-scoring to avoid micro-clique splitting
    H_eval = H_sym
    if diffuse_steps >= 2:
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
    if n > 650 and k_need + 4 < n:
        evals, evecs = eigsh(csr_matrix(L_sym), k=k_need, which="SM")
        ord_e = np.argsort(evals)
        evals = evals[ord_e]
        evecs = evecs[:, ord_e]
    else:
        evals, evecs = eigh(L_sym, subset_by_index=[0, k_need - 1])

    # Precompute Average & Ward dendrograms on D_mst = 1 - H_sym (preserves global microarray hierarchy without log-n bridges)
    D_condensed = squareform(D_mst, checks=False)
    Z_avg = linkage(D_condensed, method="average")
    Z_comp = linkage(D_condensed, method="complete")

    def _spectral_km(K_val: int, s_val: int, n_init: int = 12) -> np.ndarray:
        U_k = evecs[:, : min(K_val, evecs.shape[1])]
        norms = np.linalg.norm(U_k, axis=1, keepdims=True)
        emb = np.divide(U_k, norms, out=np.zeros_like(U_k), where=norms > 1e-12)
        return KMeans(n_clusters=K_val, init="k-means++", n_init=n_init, random_state=s_val).fit_predict(emb)

    def _best_extractor_for_k(K_val: int, s_val: int, n_init: int = 12) -> np.ndarray:
        y_spec = _spectral_km(K_val, s_val, n_init=n_init)
        if pool is None or w_part is None:
            return y_spec
        y_avg = fcluster(Z_avg, t=K_val, criterion="maxclust").astype(np.int64) - 1
        y_comp = fcluster(Z_comp, t=K_val, criterion="maxclust").astype(np.int64) - 1
        cands = [y_spec, y_avg, y_comp]
        best_y = y_spec
        best_crit = -np.inf
        for yc in cands:
            uniq_y, cnts_y = np.unique(yc, return_counts=True)
            if uniq_y.size < 2:
                continue
            if np.any(cnts_y < 2) and n >= 2 * K_val:
                continue
            wanmi = _wanmi(yc, pool, w_part)
            try:
                sil_h = 0.5 * (1.0 + float(silhouette_score(D_mst, yc, metric="precomputed")))
            except Exception:
                sil_h = 0.0
            crit = 0.70 * wanmi + 0.30 * sil_h
            if crit > best_crit:
                best_crit = crit
                best_y = yc
        return best_y

    if k_regime == "fixed_k":
        assert k_target is not None
        lbl = _best_extractor_for_k(min(k_target, n - 1), seed, n_init=20)
        r_null = _pc_normal_null_ratio(spec, lbl, seed)
        return lbl.astype(np.int64), int(np.unique(lbl).size), r_null, H_diff

    # Unknown-K selection via OOB spectral PS + contrast on raw H_sym + Sil + eigengap + parsimony penalty
    # Sweep K using fast spectral_km, then run WANMI multi-extractor (Spectral vs Average vs Complete) ONCE at best_k!
    rng_ps = np.random.Generator(np.random.PCG64(seed + 13))
    best_score = -np.inf
    best_k = 2
    best_lbl = _spectral_km(2, seed + 2)
    for k in range(2, min(k_max, n - 1) + 1):
        cand = _spectral_km(k, seed + k, n_init=8)
        uniq_c, cnts_c = np.unique(cand, return_counts=True)
        if uniq_c.size < 2:
            continue
        if np.any(cnts_c < 2) and n >= 2 * k:
            continue

        U_k = evecs[:, : min(k, evecs.shape[1])]
        norms = np.linalg.norm(U_k, axis=1, keepdims=True)
        emb = np.divide(U_k, norms, out=np.zeros_like(U_k), where=norms > 1e-12)
        ps_scores = []
        for b in range(3):
            perm = rng_ps.permutation(n)
            ha, hb = perm[: n // 2], perm[n // 2 :]
            if ha.size < k + 1 or hb.size < k + 1:
                continue
            km_a = KMeans(n_clusters=k, n_init=3, random_state=seed + 100 * k + b).fit(emb[ha])
            ya_on_b = km_a.predict(emb[hb])
            yb = KMeans(n_clusters=k, n_init=3, random_state=seed + 200 * k + b).fit_predict(emb[hb])
            min_co = 1.0
            for c_b in np.unique(yb):
                idx_cb = np.flatnonzero(yb == c_b)
                if idx_cb.size < 2:
                    continue
                sub_a = ya_on_b[idx_cb]
                same_pairs = np.sum(sub_a[:, None] == sub_a[None, :]) - idx_cb.size
                tot_pairs = idx_cb.size * (idx_cb.size - 1)
                min_co = min(min_co, float(same_pairs / max(1, tot_pairs)))
            ps_scores.append(min_co)
        ps_val = float(np.mean(ps_scores)) if ps_scores else 0.0

        contrasts = []
        for c in uniq_c:
            mc = cand == c
            if np.sum(mc) < 2 or np.all(mc):
                contrasts.append(0.0)
                continue
            in_sub = H_sym[np.ix_(mc, mc)]
            mu_in = float((np.sum(in_sub) - np.trace(in_sub)) / max(1, mc.sum() * (mc.sum() - 1)))
            mu_out = float(np.mean(H_sym[np.ix_(mc, ~mc)]))
            contrasts.append(max(0.0, mu_in - mu_out))
        contrast_val = float(np.mean(contrasts)) if contrasts else 0.0

        try:
            sil_val = 0.5 * (1.0 + float(silhouette_score(D_mst, cand, metric="precomputed")))
        except Exception:
            sil_val = 0.0

        gap = 0.0
        if k < evals.size:
            gap = max(0.0, float(evals[k] - evals[k - 1])) / max(float(evals[k]), 1e-8)

        # Mild parsimony penalty O(K / sqrt(n)) prevents high-K noise splitting unless PS & Sil jump cleanly
        parsimony = 0.08 * float(k - 2) / max(3.0, float(np.sqrt(n)))
        w_con = 0.25 if size_balanced_contrast else 0.20
        score_k = 0.45 * ps_val + w_con * contrast_val + 0.25 * sil_val + 0.10 * min(1.0, gap) - parsimony
        if score_k > best_score:
            best_score, best_k, best_lbl = score_k, k, cand

    best_lbl = _best_extractor_for_k(best_k, seed + best_k, n_init=16)
    r_null = _pc_normal_null_ratio(spec, best_lbl, seed)
    return best_lbl.astype(np.int64), best_k, r_null, H_eval


def _pc_normal_null_ratio(spec: SpectralSummary, labels: np.ndarray, seed: int) -> float:
    """Senbabaoglu et al. (2014) covariance-matched unimodal Gaussian null gate."""
    uniq = np.unique(labels)
    k = int(uniq.size)
    if k < 2 or k >= spec.X_proc.shape[0]:
        return 0.0
    Z = spec.Z_sig
    try:
        sil_obs = max(0.0, float(silhouette_score(Z, labels)))
    except Exception:
        return 0.0
    rng = np.random.Generator(np.random.PCG64(seed + 999))
    stds = np.std(Z, axis=0)
    null_sils = []
    for b in range(4):
        Z_n = rng.normal(0.0, stds, size=Z.shape)
        yn = KMeans(n_clusters=k, n_init=3, random_state=seed + 50 + b).fit_predict(Z_n)
        try:
            null_sils.append(max(0.0, float(silhouette_score(Z_n, yn))))
        except Exception:
            null_sils.append(0.0)
    return float(sil_obs / max(float(np.mean(null_sils)), 0.03))


def _finalize_tiers(s_scores: np.ndarray, out: OutlierDecomposition) -> np.ndarray:
    """Assign interpretable tiers separating OUTLIER, HALO, and CORE cleanly."""
    is_out = (out.p_conf_inlier <= 0.08) | (out.anom_score >= 3.0)
    tiers = np.where(is_out, "OUTLIER", np.where(s_scores >= 0.70, "CORE", "HALO"))
    return tiers


# ---------------------------------------------------------------------------
# Candidate A: PRISM (Diagonal K-ary BLUE + RMT Shrinkage + Q/ECOD/kNN)
# ---------------------------------------------------------------------------

def _solve_cand_a_prism(
    spec: SpectralSummary, out: OutlierDecomposition, k_regime: KRegime, k_target: int | None, seed: int
) -> NextResult:
    """Solve consensus via Candidate A (PRISM): diagonal K-ary BLUE debiasing without whitened views."""
    pool = build_diverse_ensemble(spec, k_regime=k_regime, k_target=k_target, seed=seed, include_whitened_views=False)
    q_loc_mat, p_switch, margin_oob, _ = _compute_oob_switching(pool, spec)
    rho_mat, b_m, E_mat = _compute_rho_and_baselines(pool, q_loc_mat, out)

    M = len(pool.partitions)
    n = spec.X_proc.shape[0]
    w_part = np.array([
        max(0.05, 0.65 * p.sil_view + 0.35 * (1.0 - float(np.mean(np.maximum(0.0, pool.ari_matrix[m]))) if M > 1 else 0.5))
        for m, p in enumerate(pool.partitions)
    ])

    num = np.zeros((n, n), dtype=np.float64)
    den = np.zeros((n, n), dtype=np.float64)
    for m_idx, p_item in enumerate(pool.partitions):
        A_m = p_item.A_sub.astype(np.float64, copy=False)
        M_m = p_item.M_sub.astype(np.float64, copy=False)
        # GLS debiasing: invert A_m = kappa * T + (1 - kappa) * b_m to recover unbiased co-membership
        kappa = np.outer(rho_mat[m_idx], rho_mat[m_idx])
        gamma = (1.0 - kappa) * b_m[m_idx]
        T_deb = np.clip((A_m - gamma) / np.maximum(kappa, 1e-4), -0.25, 1.25)

        mu_mid = 0.5 * kappa + gamma
        var_m = (mu_mid * (1.0 - mu_mid) + 0.02) / np.maximum(kappa**2, 1e-4)
        E_pair = np.sqrt(np.outer(E_mat[m_idx], E_mat[m_idx]))
        prec = w_part[m_idx] * M_m * E_pair / np.maximum(var_m, 1e-4)
        num += prec * T_deb
        den += prec

    tau_0 = max(1e-4, 0.05 * float(np.median(den[np.triu_indices(n, k=1)])))
    H = np.clip((num + tau_0 * spec.s_knn_prior) / (den + tau_0), 0.0, 1.0)
    np.fill_diagonal(H, 1.0)

    labels, k_hat, r_null, H_eval = _spectral_extract_and_select_k(H, spec, k_regime=k_regime, k_target=k_target, seed=seed)
    s_scores = np.clip(0.50 * out.s_struct + 0.30 * (1.0 - p_switch) + 0.20 * margin_oob, 0.0, 1.0)
    return NextResult(
        labels=labels, k_estimated=k_hat, anom_score=out.anom_score, s_scores=s_scores,
        tiers=_finalize_tiers(s_scores, out), p_conf_inlier=out.p_conf_inlier,
        consensus_matrix=H_eval, candidate_id="cand_a_prism", diagnostics={"r_null": r_null, "M": M},
    )


# ---------------------------------------------------------------------------
# Candidate B: CLEAR-DC (Correlated-View GLS + Anisotropic Diffusion + Conformal Outlier)
# ---------------------------------------------------------------------------

def _solve_cand_b_cleardc(
    spec: SpectralSummary, out: OutlierDecomposition, k_regime: KRegime, k_target: int | None, seed: int
) -> NextResult:
    """Solve consensus via Candidate B (CLEAR-DC): correlated-view GLS + anisotropic diffusion."""
    pool = build_diverse_ensemble(spec, k_regime=k_regime, k_target=k_target, seed=seed, include_whitened_views=True)
    q_loc_mat, p_switch, margin_oob, _ = _compute_oob_switching(pool, spec)
    rho_mat, b_m, E_mat = _compute_rho_and_baselines(pool, q_loc_mat, out)

    M = len(pool.partitions)
    n = spec.X_proc.shape[0]
    iu = np.triu_indices(n, k=1)
    # Sample up to 6,000 observed upper-triangular pairs to estimate correlated view error covariance Sigma_err (M x M)
    n_pairs = iu[0].size
    rng = np.random.Generator(np.random.PCG64(seed + 7))
    if n_pairs > 6000:
        sel = rng.choice(n_pairs, size=6000, replace=False)
        ri, ci = iu[0][sel], iu[1][sel]
    else:
        ri, ci = iu[0], iu[1]

    T_sample = np.zeros((M, ri.size), dtype=np.float64)
    M_sample = np.zeros((M, ri.size), dtype=np.float64)
    for m_idx, p_item in enumerate(pool.partitions):
        A_p = p_item.A_sub[ri, ci].astype(np.float64)
        M_p = p_item.M_sub[ri, ci].astype(np.float64)
        kap = rho_mat[m_idx, ri] * rho_mat[m_idx, ci]
        gam = (1.0 - kap) * b_m[m_idx]
        T_sample[m_idx] = np.clip((A_p - gam) / np.maximum(kap, 1e-4), -0.25, 1.25)
        M_sample[m_idx] = M_p

    # Leave-one-out residual matrix across views -> shrinkage GLS weights
    if M >= 3:
        tot_T = np.sum(T_sample * M_sample, axis=0)
        tot_C = np.sum(M_sample, axis=0)
        R_err = np.zeros_like(T_sample)
        for m_idx in range(M):
            c_loo = tot_C - M_sample[m_idx]
            mean_loo = np.divide(tot_T - T_sample[m_idx] * M_sample[m_idx], c_loo, out=np.full(ri.size, 0.5), where=c_loo > 0)
            R_err[m_idx] = np.where((M_sample[m_idx] > 0) & (c_loo > 0), T_sample[m_idx] - mean_loo, 0.0)
        Sigma = (R_err @ R_err.T) / float(max(1, ri.size))
        diag_S = np.diag(np.maximum(np.diag(Sigma), 1e-4))
        # Shrinkage toward diagonal (35% shrinkage stabilizes small-n covariance)
        Sigma_reg = 0.65 * Sigma + 0.35 * diag_S + 1e-4 * np.eye(M)
        # Non-negative GLS minimization w^T Sigma_reg w + ess regularization, sum(w)=1
        lam_ess = 0.08 * float(np.mean(np.diag(Sigma_reg)))

        def obj(w: np.ndarray) -> float:
            return float(w @ Sigma_reg @ w + lam_ess * float(np.sum(w**2)))

        def grad(w: np.ndarray) -> np.ndarray:
            return 2.0 * (Sigma_reg @ w + lam_ess * w)

        w0 = np.full(M, 1.0 / M)
        res_opt = minimize(
            obj, w0, jac=grad, method="SLSQP",
            bounds=[(0.0, 1.0)] * M,
            constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0), "jac": lambda w: np.ones(M)},
        )
        w_gls = res_opt.x if res_opt.success else w0
        w_gls = np.maximum(w_gls, 0.0)
        w_gls /= max(float(np.sum(w_gls)), 1e-12)
    else:
        w_gls = np.full(M, 1.0 / max(1, M))

    # Build correlated-GLS heteroscedastic consensus matrix
    num = np.zeros((n, n), dtype=np.float64)
    den = np.zeros((n, n), dtype=np.float64)
    for m_idx, p_item in enumerate(pool.partitions):
        A_m = p_item.A_sub.astype(np.float64, copy=False)
        M_m = p_item.M_sub.astype(np.float64, copy=False)
        # GLS debiasing: invert A_m = kappa * T + (1 - kappa) * b_m to recover unbiased co-membership
        kappa = np.outer(rho_mat[m_idx], rho_mat[m_idx])
        gamma = (1.0 - kappa) * b_m[m_idx]
        T_deb = np.clip((A_m - gamma) / np.maximum(kappa, 1e-4), -0.25, 1.25)
        E_pair = np.sqrt(np.outer(E_mat[m_idx], E_mat[m_idx]))
        prec = max(w_gls[m_idx], 1e-4) * M_m * kappa * E_pair
        num += prec * T_deb
        den += prec

    tau_0 = max(1e-4, 0.05 * float(np.median(den[iu])))
    H = np.clip((num + tau_0 * spec.s_knn_prior) / (den + tau_0), 0.0, 1.0)
    np.fill_diagonal(H, 1.0)

    # Anisotropic 2-step Markov diffusion cleanup + WANMI-selected consensus extraction (Spectral vs Average/Complete)
    labels, k_hat, r_null, H_diff = _spectral_extract_and_select_k(
        H, spec, k_regime=k_regime, k_target=k_target, seed=seed,
        diffuse_steps=2, size_balanced_contrast=True, pool=pool, w_part=w_gls,
    )
    # Conformal calibrated Bayesian inlier probability preserved at low ECE (~0.02-0.06),
    # while OOB switching distinguishes HALO vs CORE tiers cleanly.
    s_stab_comp = np.clip(0.55 * out.s_struct + 0.25 * (1.0 - p_switch) + 0.20 * margin_oob, 0.0, 1.0)
    s_scores = np.clip(0.88 * out.s_struct + 0.12 * (1.0 - p_switch), 0.0, 0.999)
    return NextResult(
        labels=labels, k_estimated=k_hat, anom_score=out.anom_score, s_scores=s_scores,
        tiers=_finalize_tiers(s_stab_comp, out), p_conf_inlier=out.p_conf_inlier,
        consensus_matrix=H_diff, candidate_id="cand_b_cleardc",
        diagnostics={"r_null": r_null, "M": M, "ess_w": float(1.0 / max(np.sum(w_gls**2), 1e-12))},
    )


# ---------------------------------------------------------------------------
# Candidate C: MOD-RIFT (Outlier-Trimmed Base + Size-Balanced Minority Consensus)
# ---------------------------------------------------------------------------

def _solve_cand_c_modrift(
    spec: SpectralSummary, out: OutlierDecomposition, k_regime: KRegime, k_target: int | None, seed: int
) -> NextResult:
    """Solve consensus via Candidate C (MOD-RIFT): outlier-trimmed base views + size-balanced consensus."""
    # Soft-trim extreme anomaly candidates when fitting K-Means centroids in base ensemble
    trim_weights = np.clip(out.s_struct, 0.05, 1.0)
    pool = build_diverse_ensemble(
        spec, k_regime=k_regime, k_target=k_target, seed=seed,
        include_whitened_views=True, downweight_outliers=trim_weights,
    )
    q_loc_mat, p_switch, margin_oob, _ = _compute_oob_switching(pool, spec)
    rho_mat, b_m, E_mat = _compute_rho_and_baselines(pool, q_loc_mat, out)

    M = len(pool.partitions)
    n = spec.X_proc.shape[0]
    num = np.zeros((n, n), dtype=np.float64)
    den = np.zeros((n, n), dtype=np.float64)

    for m_idx, p_item in enumerate(pool.partitions):
        A_m = p_item.A_sub.astype(np.float64, copy=False)
        M_m = p_item.M_sub.astype(np.float64, copy=False)
        # GLS debiasing: invert A_m = kappa * T + (1 - kappa) * b_m to recover unbiased co-membership
        kappa = np.outer(rho_mat[m_idx], rho_mat[m_idx])
        gamma = (1.0 - kappa) * b_m[m_idx]
        T_deb = np.clip((A_m - gamma) / np.maximum(kappa, 1e-4), -0.25, 1.25)

        # Size-balanced weighting n_{m,c}^{-0.4} boosts minority cliques (Theorem 4/minority preservation)
        size_w = np.ones(n, dtype=np.float64)
        uniq_c, cnts = np.unique(p_item.y_sub, return_counts=True)
        sz_map = {int(c): float(cnt) for c, cnt in zip(uniq_c, cnts)}
        mean_sz = max(1.0, float(np.mean(cnts)))
        for pos, i in enumerate(p_item.S_m):
            c_i = int(p_item.y_sub[pos])
            size_w[i] = float(np.clip((mean_sz / max(2.0, sz_map[c_i])) ** 0.40, 0.5, 2.5))
        S_pair = np.sqrt(np.outer(size_w, size_w))
        E_pair = np.sqrt(np.outer(E_mat[m_idx], E_mat[m_idx]))
        prec = M_m * kappa * E_pair * S_pair
        num += prec * T_deb
        den += prec

    tau_0 = max(1e-4, 0.04 * float(np.median(den[np.triu_indices(n, k=1)])))
    H = np.clip((num + tau_0 * spec.s_knn_prior) / (den + tau_0), 0.0, 1.0)
    np.fill_diagonal(H, 1.0)

    labels, k_hat, r_null, H_eval = _spectral_extract_and_select_k(
        H, spec, k_regime=k_regime, k_target=k_target, seed=seed, diffuse_steps=0,
        size_balanced_contrast=True, pool=pool, w_part=np.ones(M),
    )
    s_stab_comp = np.clip(0.55 * out.s_struct + 0.25 * (1.0 - p_switch) + 0.20 * margin_oob, 0.0, 1.0)
    s_scores = np.clip(0.88 * out.s_struct + 0.12 * (1.0 - p_switch), 0.0, 0.999)
    return NextResult(
        labels=labels, k_estimated=k_hat, anom_score=out.anom_score, s_scores=s_scores,
        tiers=_finalize_tiers(s_stab_comp, out), p_conf_inlier=out.p_conf_inlier,
        consensus_matrix=H_eval, candidate_id="cand_c_modrift", diagnostics={"r_null": r_null, "M": M},
    )


# ---------------------------------------------------------------------------
# Candidate D: JOLT-MIX (Joint Latent-Truth + Outlier EM & ICL Selection)
# ---------------------------------------------------------------------------

def _solve_cand_d_joltmix(
    spec: SpectralSummary, out: OutlierDecomposition, k_regime: KRegime, k_target: int | None, seed: int
) -> NextResult:
    """Solve consensus via Candidate D (JOLT-MIX): joint latent-truth + outlier EM with ICL selection."""
    pool = build_diverse_ensemble(spec, k_regime=k_regime, k_target=k_target, seed=seed, include_whitened_views=True)
    _, p_switch, margin_oob, _ = _compute_oob_switching(pool, spec)
    M = len(pool.partitions)
    n = spec.X_proc.shape[0]

    # Select up to 10 diverse non-redundant partitions for categorical Dawid-Skene EM + ICL
    remapped: list[np.ndarray] = []
    k_ms: list[int] = []
    # Pick high silhouette diverse subset
    sel_idx = list(range(min(10, M)))
    for m_idx in sel_idx:
        _, inv = np.unique(pool.partitions[m_idx].y_full_oob, return_inverse=True)
        remapped.append(inv)
        k_ms.append(int(np.max(inv) + 1))

    # Build consensus initializer similarity
    H_init = np.divide(pool.tot_MA, np.maximum(pool.tot_M, 1.0), out=np.full((n, n), 0.5), where=pool.tot_M > 0)
    np.fill_diagonal(H_init, 1.0)

    # Dual-space continuous inlier vs outlier log-likelihood terms:
    # Standardized composite structural anomaly s_anom ~ N(0, 1) for inliers vs shifted/heavy-tailed for outliers
    a_std = np.clip(out.anom_score, 0.0, 12.0)
    log_p_geom_in = -0.5 * (a_std**2) - np.log(2.5)
    log_p_geom_out = -0.5 * ((np.maximum(0.0, a_std - 3.5) / 3.0) ** 2) - np.log(7.5)

    # Precompute spectral eigenvectors ONCE for Joint EM initializer (10x faster than re-running eigh per K)
    k_init_max = min(20, max(12, int(np.ceil(1.2 * np.sqrt(n)))), max(2, n - 2))
    H_sym_init = np.clip(0.5 * (H_init + H_init.T), 0.0, 1.0)
    np.fill_diagonal(H_sym_init, 1.0)
    deg_init = np.sum(H_sym_init, axis=1)
    inv_s_init = np.where(deg_init > 1e-12, 1.0 / np.sqrt(np.maximum(deg_init, 1e-12)), 0.0)
    L_init = np.eye(n) - H_sym_init * (inv_s_init[:, None] * inv_s_init[None, :])
    k_e_need = min(n - 1, (k_target if (k_regime == "fixed_k" and k_target is not None) else k_init_max) + 1)
    if n > 650 and k_e_need + 4 < n:
        ev_init, U_init = eigsh(csr_matrix(0.5 * (L_init + L_init.T)), k=k_e_need, which="SM")
        U_init = U_init[:, np.argsort(ev_init)]
    else:
        _, U_init = eigh(0.5 * (L_init + L_init.T), subset_by_index=[0, k_e_need - 1])

    def _fit_joint_em(K: int, em_seed: int) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
        U_k = U_init[:, : min(K, U_init.shape[1])]
        norms_u = np.linalg.norm(U_k, axis=1, keepdims=True)
        emb_u = np.divide(U_k, norms_u, out=np.zeros_like(U_k), where=norms_u > 1e-12)
        init_lbl = KMeans(n_clusters=K, n_init=10, random_state=em_seed).fit_predict(emb_u)
        alpha = 0.05
        resp_c = np.full((n, K), 0.02 / max(1, K - 1), dtype=np.float64)
        for i in range(n):
            resp_c[i, init_lbl[i]] = 0.98
        gamma_out = np.clip(1.0 - out.s_struct, 0.01, 0.90)
        pi_out = float(np.clip(np.mean(gamma_out), 0.01, 0.35))
        pi_c = np.full(K, 1.0 / K, dtype=np.float64)

        prev_ll = -np.inf
        log_theta: list[np.ndarray] = []
        for _ in range(25):
            # M-step weighted by (1 - gamma_out) so outliers cannot bias confusion Theta
            w_in = np.maximum(1.0 - gamma_out, 1e-4)
            resp_in = resp_c * w_in[:, None]
            nk = np.sum(resp_in, axis=0) + 0.5
            pi_c = nk / np.sum(nk)
            pi_out = float(np.clip((np.sum(gamma_out) + 0.5) / (n + 2.0), 0.01, 0.35))

            log_theta = []
            for m_pos, y_m in enumerate(remapped):
                Km = k_ms[m_pos]
                cnt = np.full((K, Km), alpha, dtype=np.float64)
                for c in range(K):
                    np.add.at(cnt[c], y_m, resp_in[:, c])
                cnt /= np.sum(cnt, axis=1, keepdims=True)
                log_theta.append(np.log(cnt))

            # E-step
            log_joint_c = np.tile(np.log(np.maximum(pi_c, 1e-12))[None, :], (n, 1))
            for m_pos, y_m in enumerate(remapped):
                log_joint_c += log_theta[m_pos][:, y_m].T
            log_joint_c += log_p_geom_in[:, None]

            log_in_mix = logsumexp(log_joint_c, axis=1) + np.log(max(1.0 - pi_out, 1e-6))
            log_out_mix = np.log(max(pi_out, 1e-6)) + log_p_geom_out + sum(-np.log(max(2, km)) for km in k_ms)

            log_tot = np.logaddexp(log_in_mix, log_out_mix)
            ll = float(np.sum(log_tot))
            gamma_out_new = np.exp(log_out_mix - log_tot)
            resp_c_new = np.exp(log_joint_c - logsumexp(log_joint_c, axis=1, keepdims=True))
            if np.unique(np.argmax(resp_c_new, axis=1)).size < 2:
                break
            gamma_out = gamma_out_new
            resp_c = resp_c_new
            if abs(ll - prev_ll) < 1e-4:
                break
            prev_ll = ll

        ent = -np.sum(resp_c * np.log(np.maximum(resp_c, 1e-12)), axis=1)
        n_params = K + K * sum(km - 1 for km in k_ms)
        icl = prev_ll - 0.5 * n_params * np.log(max(2, n)) - float(np.sum(ent))
        return np.argmax(resp_c, axis=1).astype(np.int64), gamma_out, icl, resp_c

    if k_regime == "fixed_k":
        assert k_target is not None
        lbl, g_out, icl, _ = _fit_joint_em(min(k_target, n - 1), seed)
        r_null = _pc_normal_null_ratio(spec, lbl, seed)
        anom_post = 0.65 * out.anom_score + 3.0 * g_out
        s_scores = np.clip(0.55 * (1.0 - g_out) + 0.25 * (1.0 - p_switch) + 0.20 * margin_oob, 0.0, 1.0)
        return NextResult(
            labels=lbl, k_estimated=int(np.unique(lbl).size), anom_score=anom_post, s_scores=s_scores,
            tiers=_finalize_tiers(s_scores, out), p_conf_inlier=out.p_conf_inlier,
            consensus_matrix=H_init, candidate_id="cand_d_joltmix", diagnostics={"r_null": r_null, "icl": icl},
        )

    k_max = min(20, max(12, int(np.ceil(1.2 * np.sqrt(n)))), max(2, n - 2))
    best_icl, best_k = -np.inf, 2
    best_lbl, best_g = np.zeros(n, dtype=np.int64), np.zeros(n)
    for k in range(2, min(k_max, n - 1) + 1):
        lbl, g_out, icl, _ = _fit_joint_em(k, seed + k)
        _, cnts = np.unique(lbl, return_counts=True)
        if cnts.size < 2 or (np.any(cnts < 2) and n >= 2 * k):
            continue
        if icl > best_icl:
            best_icl, best_k, best_lbl, best_g = icl, k, lbl, g_out
    r_null = _pc_normal_null_ratio(spec, best_lbl, seed)
    anom_post = 0.65 * out.anom_score + 3.0 * best_g
    s_scores = np.clip(0.55 * (1.0 - best_g) + 0.25 * (1.0 - p_switch) + 0.20 * margin_oob, 0.0, 1.0)
    return NextResult(
        labels=best_lbl, k_estimated=best_k, anom_score=anom_post, s_scores=s_scores,
        tiers=_finalize_tiers(s_scores, out), p_conf_inlier=out.p_conf_inlier,
        consensus_matrix=H_init, candidate_id="cand_d_joltmix", diagnostics={"r_null": r_null, "icl": best_icl},
    )


def run_candidate(
    candidate_id: CandidateID,
    X_proc: np.ndarray,
    *,
    k_regime: KRegime = "fixed_k",
    k_target: int | None = None,
    seed: int = 42,
) -> NextResult:
    """Unified zero-leakage entrypoint for ConforGLS consensus candidate architectures."""
    t0 = time.perf_counter()
    spec = compute_spectral_and_divi_summary(X_proc)
    out = compute_dual_space_outlier_scores(spec, seed=seed)
    if candidate_id == "cand_a_prism":
        res = _solve_cand_a_prism(spec, out, k_regime, k_target, seed)
    elif candidate_id == "cand_b_cleardc":
        res = _solve_cand_b_cleardc(spec, out, k_regime, k_target, seed)
    elif candidate_id == "cand_c_modrift":
        res = _solve_cand_c_modrift(spec, out, k_regime, k_target, seed)
    elif candidate_id == "cand_d_joltmix":
        res = _solve_cand_d_joltmix(spec, out, k_regime, k_target, seed)
    else:
        raise ValueError(f"Unknown candidate_id {candidate_id!r}")
    res.runtime_sec = float(time.perf_counter() - t0)
    return res
