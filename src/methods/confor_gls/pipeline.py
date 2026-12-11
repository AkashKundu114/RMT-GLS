"""ConforGLS pipeline: RMT-shrunk Correlated-GLS BLUE, soft outlier trimming, and conformal Q/ECOD/Isolation/LOF calibration."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from scipy.optimize import minimize

from .consensus_solver import (
    _compute_oob_switching,
    _compute_rho_and_baselines,
    _finalize_tiers,
    _spectral_extract_and_select_k,
)
from .ensemble_views import build_diverse_ensemble
from .outlier_engine import compute_dual_space_outlier_scores
from .spectral_core import compute_spectral_and_divi_summary

KRegime = Literal["fixed_k", "unknown_k"]


@dataclass
class ConforGLSResult:
    """Result container for ConforGLS clustering, conformal p-values, and reliability tiers."""

    labels: np.ndarray
    k_estimated: int
    anom_score: np.ndarray
    s_scores: np.ndarray
    tiers: np.ndarray
    p_conf_inlier: np.ndarray
    consensus_matrix: np.ndarray
    r_null: float
    is_null_like: bool
    status: str = "SUCCESS"
    diagnostics: dict[str, Any] = field(default_factory=dict)
    runtime_sec: float = 0.0


def run_confor_gls(
    X_proc: np.ndarray,
    *,
    k_regime: KRegime = "fixed_k",
    k_target: int | None = None,
    seed: int = 42,
) -> ConforGLSResult:
    """Execute zero-leakage ConforGLS clustering and conformal anomaly calibration."""
    t0 = time.perf_counter()
    spec = compute_spectral_and_divi_summary(X_proc)
    out = compute_dual_space_outlier_scores(spec, seed=seed)

    # Soft outlier trimming prevents high-contamination spikes from distorting base K-Means centroids
    trim_weights = np.clip(out.s_struct, 0.05, 1.0)
    pool = build_diverse_ensemble(
        spec,
        k_regime=k_regime,
        k_target=k_target,
        seed=seed,
        include_whitened_views=True,
        downweight_outliers=trim_weights,
    )
    q_loc_mat, p_switch, margin_oob, _ = _compute_oob_switching(pool, spec)
    rho_mat, b_m, E_mat = _compute_rho_and_baselines(pool, q_loc_mat, out)

    M = len(pool.partitions)
    n = spec.X_proc.shape[0]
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

    # Shrinkage-regularized Correlated-View GLS (Theorem 1 Part 3):
    # 35% diagonal shrinkage stabilizes small-sample error covariance; ESS penalty prevents single-view collapse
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

    # Build K-ary debiased Correlated-GLS consensus with mild minority balancing
    num = np.zeros((n, n), dtype=np.float64)
    den = np.zeros((n, n), dtype=np.float64)
    for m_idx, p_item in enumerate(pool.partitions):
        A_m = p_item.A_sub.astype(np.float64, copy=False)
        M_m = p_item.M_sub.astype(np.float64, copy=False)
        # Debias observed co-association by removing random label-collision baseline gamma = (1 - kappa) * b_m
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

    labels, k_hat, r_null, H_diff = _spectral_extract_and_select_k(
        H, spec, k_regime=k_regime, k_target=k_target, seed=seed,
        diffuse_steps=2, size_balanced_contrast=True, pool=pool, w_part=w_gls,
    )

    # Combine conformal structural inlier score with OOB switching stability for CORE/HALO/OUTLIER tiers
    s_stab_comp = np.clip(0.55 * out.s_struct + 0.25 * (1.0 - p_switch) + 0.20 * margin_oob, 0.0, 1.0)
    s_scores = np.clip(0.88 * out.s_struct + 0.12 * (1.0 - p_switch), 0.0, 0.999)
    return ConforGLSResult(
        labels=labels,
        k_estimated=k_hat,
        anom_score=out.anom_score,
        s_scores=s_scores,
        tiers=_finalize_tiers(s_stab_comp, out),
        p_conf_inlier=out.p_conf_inlier,
        consensus_matrix=H_diff,
        r_null=float(r_null),
        is_null_like=bool(r_null < 1.15),
        status="SUCCESS",
        diagnostics={"r_null": float(r_null), "M": M, "ess_w": float(1.0 / max(np.sum(w_gls**2), 1e-12))},
        runtime_sec=float(time.perf_counter() - t0),
    )
