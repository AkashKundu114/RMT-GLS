"""Hybrid_SpecDual_CERTIS: Unified Dual-Domain Spectral + Conformal GLS Consensus Clustering.

Combines the complementary strengths of SpecDual-EC and CERTIS-Q:
  1. Stage 1 (Outlier-Trimmed MAD Screening): Runs CERTIS-Q's dual-space conformal outlier
     engine (Q-residuals + ECOD + Subspace iForest + LOF) to obtain structural inlier
     weights ``trim_weights``, then computes SpecDual's continuous winsorization and
     MAD-contrast + log-dispersion feature weights on the inlier-supported subset.
  2. Stage 2 (Dual-Domain View Bank): Fuses CERTIS-Q's RMT Gavish-Donoho shrunk/whitened
     OOB views (KMeans, GMM, Agglomerative, k-NN Spectral) with SpecDual's non-Euclidean
     multi-metric spectral views (Pearson/Cosine & Spearman RBF Laplacians at [d_mid, d_hi]
     and Zelnik-Manor mutual-kNN Cosine Laplacian at [k, k+2]).
  3. Stage 3 (Debiased Correlated-GLS Consensus): Applies CERTIS-Q's K_m-ary symmetric-channel
     debiasing, shrinkage-regularized Correlated-View GLS (SLSQP BLUE weights), and
     0.30-power minority-class balancing over the unified view pool.
  4. Stage 4 (Spectral Extraction, K Selection & Null Gating): Extracts consensus clusters
     with Zelnik-Manor k-NN prior smoothing, pc-normal unimodal null gating, and full
     sample-level Core/Halo/Uncertain/Outlier reliability tiers.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from scipy.optimize import minimize
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from .rc_gls.consensus_solver import (
    _compute_oob_switching,
    _compute_rho_and_baselines,
    _finalize_tiers,
    _spectral_extract_and_select_k,
)
from .rc_gls.ensemble_views import BaseViewPartition, build_diverse_ensemble
from .rc_gls.outlier_engine import compute_dual_space_outlier_scores
from .rc_gls.spectral_core import compute_spectral_and_divi_summary
from .dms_ec import (
    _norm_laplacian_from_dist,
    _pearson_cosine_distance,
    _self_tuning_knn_laplacian,
    _spearman_distance,
    _winsorize_continuous,
    compute_dual_feature_weights,
)

KRegime = Literal["fixed_k", "unknown_k"]


@dataclass
class DMSCGLSResult:
    labels: np.ndarray
    k_estimated: int
    anom_score: np.ndarray
    s_scores: np.ndarray
    tiers: np.ndarray
    p_conf_inlier: np.ndarray
    consensus_matrix: np.ndarray
    feature_weights: np.ndarray
    r_null: float
    is_null_like: bool
    status: str = "SUCCESS"
    diagnostics: dict[str, Any] = field(default_factory=dict)
    runtime_sec: float = 0.0


def run_dmsc_gls(
    X_proc: np.ndarray,
    *,
    k_regime: KRegime = "fixed_k",
    k_target: int | None = None,
    seed: int = 42,
    screen_gamma: float = 0.8,
    top_spear_cap: int = 1500,
    knn_k_frac: float = 0.06,
) -> DMSCGLSResult:
    """Execute Hybrid_SpecDual_CERTIS clustering and conformal anomaly calibration."""
    t0 = time.perf_counter()
    X_arr = np.asarray(X_proc, dtype=np.float64)
    n, p = X_arr.shape

    # Stage 1: RMT spectral summary + dual-space conformal outlier engine
    spec = compute_spectral_and_divi_summary(X_arr)
    out = compute_dual_space_outlier_scores(spec, seed=seed)
    trim_weights = np.clip(out.s_struct, 0.05, 1.0)

    # Outlier-aware continuous winsorization & MAD/dispersion feature screening
    X_win = _winsorize_continuous(X_arr)
    inlier_mask = trim_weights >= float(np.median(trim_weights)) if n >= 25 else np.ones(n, dtype=bool)
    if int(np.sum(inlier_mask)) >= 10:
        w_feat, rank_score = compute_dual_feature_weights(X_win[inlier_mask], screen_gamma=screen_gamma)
    else:
        w_feat, rank_score = compute_dual_feature_weights(X_win, screen_gamma=screen_gamma)
    X_screened = X_win * w_feat[None, :]

    # Stage 2a: CERTIS-Q RMT-whitened & shrunk OOB ensemble
    pool = build_diverse_ensemble(
        spec,
        k_regime=k_regime,
        k_target=k_target,
        seed=seed,
        include_whitened_views=True,
        downweight_outliers=trim_weights,
    )

    # Stage 2b: SpecDual non-Euclidean spectral views (Cosine + Spearman + Mutual-kNN Cosine)
    k_use = int(k_target) if (k_regime == "fixed_k" and k_target is not None) else max(2, int(round(np.mean([p_item.k_eff for p_item in pool.partitions]))))
    k_use = min(max(2, k_use), max(2, n - 1))
    max_dims = min(max(16, k_use + 8, int(round(0.08 * n)) + 2), max(2, n - 1))

    D_cos = _pearson_cosine_distance(X_screened)
    if p > top_spear_cap:
        top_idx = np.sort(np.argsort(rank_score)[::-1][:top_spear_cap])
        X_top = X_win[:, top_idx] * w_feat[top_idx][None, :]
    else:
        X_top = X_screened
    D_spear = _spearman_distance(X_top)
    knn_cos, _ = _self_tuning_knn_laplacian(D_cos, knn_k_frac=knn_k_frac)

    spec_bank = {
        "glap_cos": _norm_laplacian_from_dist(D_cos)[:, :max_dims],
        "glap_spear": _norm_laplacian_from_dist(D_spear)[:, :max_dims],
        "knn_cos": knn_cos[:, :max_dims],
    }

    d_mid = min(n - 1, max(k_use + 3, int(round(0.05 * n))))
    d_hi = min(n - 1, max(d_mid + 2, min(16, int(round(0.08 * n)))))
    d_k = min(n - 1, max(2, k_use))
    d_k2 = min(n - 1, max(k_use + 2, 4))

    S_all = np.arange(n, dtype=np.int64)
    O_empty = np.empty(0, dtype=np.int64)
    M_full = np.ones((n, n), dtype=np.float64)

    spec_specs: list[tuple[str, str, int, bool]] = [
        ("glap_cos", "specdual_glap_cos", d_mid, False),
        ("glap_cos", "specdual_glap_cos", d_hi, False),
        ("glap_spear", "specdual_glap_spear", d_mid, False),
        ("glap_spear", "specdual_glap_spear", d_hi, False),
        ("knn_cos", "specdual_knn_cos", d_k, True),
        ("knn_cos", "specdual_knn_cos", d_k2, False),
    ]

    for v_idx, (bank_key, fam_name, d_req, row_norm) in enumerate(spec_specs):
        Z = spec_bank[bank_key]
        Zd = Z[:, : min(d_req, Z.shape[1])]
        if row_norm:
            rn = np.linalg.norm(Zd, axis=1, keepdims=True)
            Zd = np.where(rn > 1e-12, Zd / np.maximum(rn, 1e-12), Zd)
        lbl = KMeans(
            n_clusters=k_use,
            n_init=5,
            max_iter=100,
            random_state=seed + 101 + 17 * v_idx + d_req,
        ).fit_predict(Zd).astype(np.int64)

        A_full = (lbl[:, None] == lbl[None, :]).astype(np.float64)
        np.fill_diagonal(A_full, 1.0)
        sil_v = 0.0
        uniq_c = np.unique(lbl)
        if uniq_c.size >= 2 and n > uniq_c.size:
            try:
                sil_v = float(0.5 * (1.0 + silhouette_score(Zd, lbl)))
            except Exception:
                sil_v = 0.5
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

    # Stage 3: OOB switching + K_m-ary debiasing + Shrinkage-Regularized Correlated-GLS
    q_loc_mat, p_switch, margin_oob, _ = _compute_oob_switching(pool, spec)
    rho_mat, b_m, E_mat = _compute_rho_and_baselines(pool, q_loc_mat, out)

    M = len(pool.partitions)
    iu = np.triu_indices(n, k=1)
    rng = np.random.Generator(np.random.PCG64(seed + 7))
    if iu[0].size > 6000:
        sel = rng.choice(iu[0].size, size=6000, replace=False)
        ri, ci = iu[0][sel], iu[1][sel]
    else:
        ri, ci = iu[0], iu[1]

    T_sample = np.zeros((M, ri.size), dtype=np.float64)
    M_sample = np.zeros((M, ri.size), dtype=np.float64)
    for m_idx, p_item in enumerate(pool.partitions):
        kap = rho_mat[m_idx, ri] * rho_mat[m_idx, ci]
        gam = (1.0 - kap) * b_m[m_idx]
        T_sample[m_idx] = np.clip((p_item.A_sub[ri, ci].astype(np.float64) - gam) / np.maximum(kap, 1e-4), -0.25, 1.25)
        M_sample[m_idx] = p_item.M_sub[ri, ci].astype(np.float64)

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
        Sigma_reg = 0.65 * Sigma + 0.35 * diag_S + 1e-4 * np.eye(M)
        lam_ess = 0.08 * float(np.mean(np.diag(Sigma_reg)))
        w0 = np.full(M, 1.0 / M)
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
    else:
        w_gls = np.full(M, 1.0 / max(1, M))

    num = np.zeros((n, n), dtype=np.float64)
    den = np.zeros((n, n), dtype=np.float64)
    for m_idx, p_item in enumerate(pool.partitions):
        A_m = p_item.A_sub.astype(np.float64, copy=False)
        M_m = p_item.M_sub.astype(np.float64, copy=False)
        kappa = np.outer(rho_mat[m_idx], rho_mat[m_idx])
        gamma = (1.0 - kappa) * b_m[m_idx]
        T_deb = np.clip((A_m - gamma) / np.maximum(kappa, 1e-4), -0.25, 1.25)

        size_w = np.ones(n, dtype=np.float64)
        uniq_c, cnts = np.unique(p_item.y_sub, return_counts=True)
        sz_map = {int(c): float(cnt) for c, cnt in zip(uniq_c, cnts)}
        mean_sz = max(1.0, float(np.mean(cnts)))
        for pos, i in enumerate(p_item.S_m):
            size_w[i] = float(np.clip((mean_sz / max(2.0, sz_map[int(p_item.y_sub[pos])])) ** 0.30, 0.70, 2.0))

        E_pair = np.sqrt(np.outer(E_mat[m_idx], E_mat[m_idx]))
        prec = max(w_gls[m_idx], 1e-4) * M_m * kappa * E_pair * np.sqrt(np.outer(size_w, size_w))
        num += prec * T_deb
        den += prec

    tau_0 = max(1e-4, 0.04 * float(np.median(den[iu])))
    H = np.clip((num + tau_0 * spec.s_knn_prior) / (den + tau_0), 0.0, 1.0)
    np.fill_diagonal(H, 1.0)

    # Stage 4: Spectral extraction, unknown-K selection, and pc-normal null gating
    labels, k_hat, r_null, H_diff = _spectral_extract_and_select_k(
        H, spec, k_regime=k_regime, k_target=k_target, seed=seed,
        diffuse_steps=2, size_balanced_contrast=True, pool=pool, w_part=w_gls,
    )

    s_stab_comp = np.clip(0.55 * out.s_struct + 0.25 * (1.0 - p_switch) + 0.20 * margin_oob, 0.0, 1.0)
    s_scores = np.clip(0.88 * out.s_struct + 0.12 * (1.0 - p_switch), 0.0, 0.999)
    return DMSCGLSResult(
        labels=labels,
        k_estimated=int(k_hat),
        anom_score=out.anom_score,
        s_scores=s_scores,
        tiers=_finalize_tiers(s_stab_comp, out),
        p_conf_inlier=out.p_conf_inlier,
        consensus_matrix=H_diff,
        feature_weights=w_feat,
        r_null=float(r_null),
        is_null_like=bool(r_null < 1.15),
        status="SUCCESS",
        diagnostics={"r_null": float(r_null), "M": M, "ess_w": float(1.0 / max(np.sum(w_gls**2), 1e-12))},
        runtime_sec=float(time.perf_counter() - t0),
    )
