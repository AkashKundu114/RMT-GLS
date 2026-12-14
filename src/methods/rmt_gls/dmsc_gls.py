"""DMSC_GLS: Unified Dual-Scale Multi-Metric Spectral & Conformal GLS Consensus Clustering.

Combines the complementary strengths of DualLap-EC and ConforGLS with:
  0. Stage 0 (Zero-Leakage Batch Detection & Harmonization): Conservative, label-free
     batch-axis detection (PC silhouette, broad feature participation, orthogonal-subspace
     MNN/covariance alignment, and anti-collapse verification) that activates only on
     technically batch-confounded cohorts.
  1. Stage 1 (Outlier-Trimmed MAD Screening): Dual-space conformal outlier engine
     (Q-residuals + ECOD + Subspace iForest + exact vectorized LOF/kNN) producing
     ``trim_weights``, followed by outlier-aware continuous winsorization and MAD/dispersion
     feature screening.
  2. Stage 2 (Dual-Domain View Bank): Fuses RMT Gavish-Donoho shrunk/whitened OOB views
     with non-Euclidean multi-metric spectral views (Cosine & Spearman RBF + mutual-kNN
     Cosine Laplacians). Uses an automatic O(n * m) anchor-bipartite approximation when
     n > 1,500 (m = min(256, max(64, int(sqrt(n) * 4)))) and exact dense matrices when
     n <= 1,500.
  3. Stage 3 (Debiased Correlated-GLS Consensus): Vectorized OOB switching, K_m-ary
     symmetric-channel debiasing, shrinkage-regularized Correlated-GLS weights (with
     closed-form KKT / uniform-fallback gate), and 0.30-power minority-class balancing.
  4. Stage 4 (Spectral Extraction, K Selection & Null Gating): Sparse mutual-kNN + MST
     or Nystrom/bipartite spectral extraction, unknown-K selection, pc-normal null gating,
     and sample-level Core/Halo/Outlier reliability tiers.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Literal

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

import numpy as np

from .dmsc_anchor import (
    anchor_gls_and_extract,
    append_dms_views_anchor,
    build_anchor_ensemble,
    choose_anchor_count,
    compute_anchor_oob_switching,
    compute_anchor_spectral_and_outliers,
)
from .dmsc_batch import detect_and_deconfound_batch
from .dmsc_fast import (
    append_dms_views_fast,
    build_ensemble_fast,
    compute_dual_feature_weights_fast,
    compute_oob_switching_fast,
    compute_outlier_scores_fast,
    compute_rho_baselines_fast,
    compute_spectral_summary_fast,
    solve_gls_weights,
    spectral_extract_and_select_k_fast,
    winsorize_continuous_fast,
)
from ..confor_gls.consensus_solver import _finalize_tiers

KRegime = Literal["fixed_k", "unknown_k"]


@dataclass
class DMSCGLSResult:
    """Output container for DMSC_GLS clustering and conformal anomaly calibration."""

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


def _screen_features(
    X_work: np.ndarray,
    trim_weights: np.ndarray,
    *,
    use_dms_views: bool,
    screen_gamma: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply outlier-aware winsorization and MAD/dispersion feature screening."""
    n, p = X_work.shape
    X_win = winsorize_continuous_fast(X_work)
    if not use_dms_views:
        return X_win, np.ones(p, dtype=np.float64), np.std(X_win, axis=0)

    inlier_mask = trim_weights >= float(np.median(trim_weights)) if n >= 25 else np.ones(n, dtype=bool)
    X_screen = X_win[inlier_mask] if int(np.sum(inlier_mask)) >= 10 else X_win
    w_feat, rank_score = compute_dual_feature_weights_fast(X_screen, screen_gamma=screen_gamma)
    return X_win, w_feat, rank_score


def _resolve_k_use(pool: Any, k_regime: KRegime, k_target: int | None, max_k: int) -> int:
    """Resolve effective cluster count K for DualLap-EC views, bounded by max_k."""
    k_use = (
        int(k_target)
        if (k_regime == "fixed_k" and k_target is not None)
        else max(2, int(round(np.mean([p_item.k_eff for p_item in pool.partitions]))))
    )
    return min(max(2, k_use), max(2, max_k))


def _compute_dense_consensus(
    pool: Any,
    spec: Any,
    rho_mat: np.ndarray,
    b_m: np.ndarray,
    E_mat: np.ndarray,
    *,
    n: int,
    p: int,
    k_regime: KRegime,
    seed: int,
    use_gls: bool,
    fast_gls_gate: bool,
    use_dms_views: bool,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Compute debiased Correlated-GLS weights and dense consensus matrix H."""
    M = len(pool.partitions)
    rng = np.random.Generator(np.random.PCG64(seed + 7))
    iu = np.triu_indices(n, k=1)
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

    # Correlated-GLS weights downweight redundant/correlated views to avoid double-counting,
    # while the 0.30-power inverse cluster-size factor protects minority classes.
    w_gls, gls_mode = solve_gls_weights(
        T_sample, M_sample, use_gls=use_gls, fast_gls_gate=fast_gls_gate, b_m=b_m, k_regime=k_regime
    )

    num = np.zeros((n, n), dtype=np.float32)
    den = np.zeros((n, n), dtype=np.float32)
    t_buf = np.empty((n, n), dtype=np.float32)
    p_buf = np.empty((n, n), dtype=np.float32)
    k_buf = np.empty((n, n), dtype=np.float32)
    high_pn_boost = 2.5 if (use_dms_views and n <= 500 and (p / max(1, n)) >= 20.0) else 1.0
    for m_idx, p_item in enumerate(pool.partitions):
        A_m = p_item.A_sub.astype(np.float32, copy=False)
        M_m = p_item.M_sub.astype(np.float32, copy=False)
        rho_v = rho_mat[m_idx].astype(np.float32)
        view_boost = high_pn_boost if str(p_item.view_family).startswith("specdual_") else 1.0
        np.outer(rho_v, rho_v, out=k_buf)
        bm32 = np.float32(b_m[m_idx])
        np.subtract(1.0, k_buf, out=t_buf)
        t_buf *= bm32
        np.subtract(A_m, t_buf, out=t_buf)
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

        E_v = np.sqrt(np.maximum(E_mat[m_idx].astype(np.float32) * size_w, 1e-8))
        np.outer(E_v, E_v, out=p_buf)
        p_buf *= k_buf
        p_buf *= M_m
        p_buf *= np.float32(max(w_gls[m_idx], 1e-4) * view_boost)
        den += p_buf
        p_buf *= t_buf
        num += p_buf

    tau_0 = np.float32(max(1e-4, 0.04 * float(np.median(den[ri, ci]))))
    H = np.clip((num + tau_0 * spec.s_knn_prior.astype(np.float32, copy=False)) / (den + tau_0), 0.0, 1.0).astype(
        np.float64
    )
    np.fill_diagonal(H, 1.0)
    return H, w_gls, gls_mode


def _run_anchor_path(
    X_work: np.ndarray,
    *,
    k_regime: KRegime,
    k_target: int | None,
    seed: int,
    screen_gamma: float,
    top_spear_cap: int,
    knn_k_frac: float,
    use_gls: bool,
    use_dms_views: bool,
    fast_gls_gate: bool,
) -> tuple[np.ndarray, int, float, np.ndarray, np.ndarray, str, np.ndarray, Any, np.ndarray, np.ndarray, int, int]:
    """Execute O(n * m) anchor-bipartite path for large n."""
    n, _ = X_work.shape
    m_anc = choose_anchor_count(n)
    spec, out, anc_idx, B_knn_prior = compute_anchor_spectral_and_outliers(X_work, seed=seed)
    trim_weights = np.clip(out.s_struct, 0.05, 1.0)

    X_win, w_feat, rank_score = _screen_features(
        X_work, trim_weights, use_dms_views=use_dms_views, screen_gamma=screen_gamma
    )
    pool = build_anchor_ensemble(
        spec,
        anc_idx,
        k_regime=k_regime,
        k_target=k_target,
        seed=seed,
        downweight_outliers=trim_weights,
    )

    if use_dms_views:
        k_use = _resolve_k_use(pool, k_regime, k_target, max_k=m_anc - 1)
        append_dms_views_anchor(
            pool,
            X_win,
            w_feat,
            rank_score,
            anc_idx,
            k_use=k_use,
            k_regime=k_regime,
            seed=seed,
            top_spear_cap=top_spear_cap,
            knn_k_frac=knn_k_frac,
        )

    q_loc_mat, p_switch, margin_oob = compute_anchor_oob_switching(pool, n, anc_idx)
    rho_mat, b_m, E_mat = compute_rho_baselines_fast(pool, q_loc_mat, out)
    labels, k_hat, r_null, H_out, w_gls, gls_mode = anchor_gls_and_extract(
        pool,
        spec,
        anc_idx,
        B_knn_prior,
        rho_mat,
        b_m,
        E_mat,
        k_regime=k_regime,
        k_target=k_target,
        seed=seed,
        use_gls=use_gls,
        fast_gls_gate=fast_gls_gate,
    )
    return labels, k_hat, r_null, H_out, w_gls, gls_mode, w_feat, out, p_switch, margin_oob, len(pool.partitions), m_anc


def _run_dense_path(
    X_work: np.ndarray,
    *,
    k_regime: KRegime,
    k_target: int | None,
    seed: int,
    screen_gamma: float,
    top_spear_cap: int,
    knn_k_frac: float,
    use_gls: bool,
    use_dms_views: bool,
    fast_gls_gate: bool,
) -> tuple[np.ndarray, int, float, np.ndarray, np.ndarray, str, np.ndarray, Any, np.ndarray, np.ndarray, int, int]:
    """Execute exact dense spectral + Correlated-GLS consensus path."""
    n, p = X_work.shape
    spec, raw_ranks = compute_spectral_summary_fast(X_work)
    out = compute_outlier_scores_fast(spec, raw_ranks=raw_ranks, seed=seed)
    trim_weights = np.clip(out.s_struct, 0.05, 1.0)

    X_win, w_feat, rank_score = _screen_features(
        X_work, trim_weights, use_dms_views=use_dms_views, screen_gamma=screen_gamma
    )
    pool = build_ensemble_fast(
        spec,
        k_regime=k_regime,
        k_target=k_target,
        seed=seed,
        downweight_outliers=trim_weights,
    )

    if use_dms_views:
        k_use = _resolve_k_use(pool, k_regime, k_target, max_k=n - 1)
        append_dms_views_fast(
            pool,
            X_win,
            w_feat,
            rank_score,
            k_use=k_use,
            k_regime=k_regime,
            seed=seed,
            top_spear_cap=top_spear_cap,
            knn_k_frac=knn_k_frac,
        )

    q_loc_mat, p_switch, margin_oob = compute_oob_switching_fast(pool, n)
    rho_mat, b_m, E_mat = compute_rho_baselines_fast(pool, q_loc_mat, out)
    H, w_gls, gls_mode = _compute_dense_consensus(
        pool,
        spec,
        rho_mat,
        b_m,
        E_mat,
        n=n,
        p=p,
        k_regime=k_regime,
        seed=seed,
        use_gls=use_gls,
        fast_gls_gate=fast_gls_gate,
        use_dms_views=use_dms_views,
    )
    labels, k_hat, r_null, H_out = spectral_extract_and_select_k_fast(
        H,
        spec,
        k_regime=k_regime,
        k_target=k_target,
        seed=seed,
        diffuse_steps=2,
        pool=pool,
        w_part=w_gls,
    )
    return labels, k_hat, r_null, H_out, w_gls, gls_mode, w_feat, out, p_switch, margin_oob, len(pool.partitions), 0


def run_dmsc_gls(
    X_proc: np.ndarray,
    *,
    k_regime: KRegime = "fixed_k",
    k_target: int | None = None,
    seed: int = 42,
    screen_gamma: float = 0.8,
    top_spear_cap: int = 1500,
    knn_k_frac: float = 0.06,
    anchor_threshold: int = 1500,
    use_anchor: bool = True,
    use_batch_deconfound: bool = True,
    use_gls: bool = True,
    use_dms_views: bool = True,
    fast_gls_gate: bool = True,
) -> DMSCGLSResult:
    """Execute DMSC_GLS clustering and conformal anomaly calibration."""
    t0 = time.perf_counter()
    X_arr = np.asarray(X_proc, dtype=np.float64)
    if X_arr.ndim != 2 or X_arr.shape[0] < 3 or X_arr.shape[1] < 1:
        raise ValueError(f"Expected 2D X_proc with n>=3, p>=1; got shape {X_arr.shape}.")
    if not np.all(np.isfinite(X_arr)):
        raise ValueError("X_proc must contain only finite values (no NaN or Inf).")

    n, _ = X_arr.shape

    # Stage 0: Strictly zero-label-leakage batch-axis detection & harmonization
    if use_batch_deconfound:
        X_work, batch_detected, batch_info = detect_and_deconfound_batch(X_arr, seed=seed)
    else:
        X_work, batch_detected, batch_info = X_arr, False, {"batch_detected": False}

    # Regime routing: use exact O(n^2) dense consensus for n <= 1,500 and
    # O(n * m) anchor-bipartite approximation for n > 1,500 to avoid quadratic scaling.
    anchor_mode = bool(use_anchor and n > anchor_threshold)
    path_fn = _run_anchor_path if anchor_mode else _run_dense_path
    labels, k_hat, r_null, H_out, w_gls, gls_mode, w_feat, out, p_switch, margin_oob, M, m_anc = path_fn(
        X_work,
        k_regime=k_regime,
        k_target=k_target,
        seed=seed,
        screen_gamma=screen_gamma,
        top_spear_cap=top_spear_cap,
        knn_k_frac=knn_k_frac,
        use_gls=use_gls,
        use_dms_views=use_dms_views,
        fast_gls_gate=fast_gls_gate,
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
        consensus_matrix=H_out,
        feature_weights=w_feat,
        r_null=float(r_null),
        is_null_like=bool(r_null < 1.15),
        status="SUCCESS",
        diagnostics={
            "r_null": float(r_null),
            "M": M,
            "ess_w": float(1.0 / max(np.sum(w_gls**2), 1e-12)),
            "anchor_mode": anchor_mode,
            "n_anchors": m_anc,
            "batch_detected": batch_detected,
            "batch_info": batch_info,
            "gls_mode": gls_mode,
        },
        runtime_sec=float(time.perf_counter() - t0),
    )
