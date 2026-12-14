"""RMT-GLS: Random-Matrix-Whitened Dual-Scale Conformal GLS & Anchor-Bipartite Consensus.

Unifies DualLap-EC, ConforGLS, and SR-ABGC into a single regime-adaptive algorithm:
  - N <= 1,500 (High-D omics & dense regime):
      Runs full dual-space conformal outlier trimming, winsorized MAD + mixed binary
      dispersion gates, Cosine/Spearman RBF + mutual-kNN Laplacians, RMT-whitened OOB
      views, K_m-ary debiased Correlated-GLS consensus, and pc-normal unimodal null gating.
  - N > 1,500 (Large-scale tabular/vision/cyber regime):
      Switches to O(N) RMT SVD + conformal outlier scoring, mixed continuous/binary
      DeGSA-FS gates, SR-K stability-calibrated K selection, and SR-ABGC Core-Anchor
      Bipartite Diffusion (with 25,000-landmark streaming for N > 25,000), prioritizing
      Core anchors by conformal structural inlier score (s_struct) + view agreement.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import IsolationForest
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import QuantileTransformer, normalize

from ...common.matrix_utils import align_labels
from .dmsc_gls import run_dmsc_gls
from ..sr_abgc.bipartite_consensus import run_sr_abgc
from ..sr_abgc.k_estimator import estimate_stable_k
from ..sr_abgc.mixed_screening import compute_mixed_feature_gates
from ..multiview_svd import _bipartite_svd_embedding
from ..confor_gls.outlier_engine import _ecod_multiscale, _robust_z_positive

KRegime = Literal["fixed_k", "unknown_k"]


@dataclass
class RMTGLSResult:
    """Output container for RMT-GLS clustering and conformal anomaly scoring."""

    labels: np.ndarray
    k_estimated: int
    anom_score: np.ndarray
    s_scores: np.ndarray
    tiers: np.ndarray
    p_conf_inlier: np.ndarray
    consensus_matrix: np.ndarray | None
    feature_weights: np.ndarray
    r_null: float
    is_null_like: bool
    regime_path: str
    status: str = "SUCCESS"
    diagnostics: dict[str, Any] = field(default_factory=dict)
    runtime_sec: float = 0.0


def _compute_large_n_outliers(
    X_fit: np.ndarray,
    *,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute RMT-bounded SVD projection and O(N log N) conformal outlier scores."""
    n_fit, p = X_fit.shape
    r_max = min(32, p, n_fit - 1)
    if p > r_max and r_max >= 2:
        svd = TruncatedSVD(n_components=r_max, random_state=seed)
        Z_fit = svd.fit_transform(X_fit)
        X_rec = svd.inverse_transform(Z_fit)
        q_res = np.sum((X_fit - X_rec) ** 2, axis=1)
    else:
        Z_fit = X_fit
        q_res = np.zeros(n_fit, dtype=np.float64)

    z_q = _robust_z_positive(np.cbrt(np.maximum(q_res, 0.0)))
    z_ecod = 0.65 * _robust_z_positive(_ecod_multiscale(X_fit)) + 0.35 * _robust_z_positive(_ecod_multiscale(Z_fit))
    iso = IsolationForest(n_estimators=100, max_samples=min(256, n_fit), random_state=seed)
    iso.fit(Z_fit)
    z_if = _robust_z_positive(-iso.score_samples(Z_fit))
    anom_fit = np.maximum(
        0.0,
        0.40 * np.maximum(z_q, 0.0) + 0.35 * np.maximum(z_ecod, 0.0) + 0.25 * np.maximum(z_if, 0.0),
    )

    # Conformal p-value against MAD-trimmed pseudo-inlier baseline
    med_a = float(np.median(anom_fit))
    mad_a = max(1.4826 * float(np.median(np.abs(anom_fit - med_a))), 1e-6)
    cal = anom_fit[anom_fit <= med_a + 2.5 * mad_a]
    if cal.size < 10:
        cal = anom_fit
    p_conf_fit = (1.0 + np.sum(cal[None, :] >= anom_fit[:, None], axis=1)) / float(cal.size + 1)
    s_struct_fit = np.clip(1.0 / (1.0 + np.exp(0.8 * (anom_fit - 2.2))), 0.05, 1.0)
    return Z_fit, anom_fit, p_conf_fit, s_struct_fit


def _build_large_n_views(
    X_fit: np.ndarray,
    Z_fit: np.ndarray,
    anom_fit: np.ndarray,
    k_use: int,
    *,
    seed: int,
) -> list[np.ndarray]:
    """Generate diverse base clustering views in Euclidean, Cosine, GMM, and bipartite SVD subspaces."""
    n_fit, p = X_fit.shape
    partitions: list[np.ndarray] = []
    Z_cos = normalize(Z_fit, norm="l2")

    # Only filter extreme gross tails (> 98.5th pct & anom > 4.5) so minority classes stay in-pool
    anom_cut = max(4.5, float(np.percentile(anom_fit, 98.5)))
    inlier_pool = np.where(anom_fit <= anom_cut)[0]
    if len(inlier_pool) < max(k_use * 3, 50):
        inlier_pool = np.arange(n_fit)

    batch_size = min(2048, n_fit)
    for v_i in range(3):
        lbl = MiniBatchKMeans(
            n_clusters=k_use, n_init=3, max_iter=80, batch_size=batch_size, random_state=seed + 13 * v_i
        ).fit_predict(Z_fit)
        partitions.append(lbl.astype(np.int64))
    for v_i in range(2):
        km_c = MiniBatchKMeans(
            n_clusters=k_use, n_init=3, max_iter=80, batch_size=batch_size, random_state=seed + 53 * v_i
        ).fit(Z_cos[inlier_pool])
        partitions.append(km_c.predict(Z_cos).astype(np.int64))
    if n_fit <= 6000:
        gmm = GaussianMixture(n_components=k_use, covariance_type="diag", reg_covar=1e-4, n_init=2, random_state=seed)
        gmm.fit(Z_fit[inlier_pool])
        partitions.append(gmm.predict(Z_fit).astype(np.int64))

    # IRLS multi-view bipartite anchor SVD (Quantile-Normal + RMT + Cosine):
    # iteratively downweights noisy/heavy-tailed views and captures nonlinear
    # manifold structure in O(N) without materializing an N x N matrix.
    q_cols = np.arange(min(p, 64))
    V3_q = QuantileTransformer(
        n_quantiles=min(n_fit, 150), output_distribution="normal", random_state=seed
    ).fit_transform(X_fit[:, q_cols]).astype(np.float32)
    U_spec, _, _ = _bipartite_svd_embedding(
        [Z_fit.astype(np.float32), Z_cos.astype(np.float32), V3_q],
        max_sv=k_use + 2,
        n_anchors=min(180, max(24, n_fit // 4)),
        seed=seed,
    )
    U_norm = normalize(U_spec[:, : min(k_use, U_spec.shape[1])], norm="l2")
    lbl_bip = MiniBatchKMeans(
        n_clusters=k_use, n_init=3, max_iter=80, batch_size=batch_size, random_state=seed + 79
    ).fit_predict(U_norm)
    partitions.append(lbl_bip.astype(np.int64))
    return partitions


def _compute_view_agreement(
    partitions: list[np.ndarray],
    s_struct_fit: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute ARI-based view weights and combined per-sample reliability scores."""
    m_v = len(partitions)
    w_v = np.zeros(m_v, dtype=np.float64)
    for i in range(m_v):
        aris = [adjusted_rand_score(partitions[i], partitions[j]) for j in range(m_v) if i != j]
        w_v[i] = max(0.05, float(np.mean(aris))) ** 1.4
    w_v /= max(1e-8, float(np.sum(w_v)))

    ref = partitions[int(np.argmax(w_v))]
    aligned = [align_labels(ref, p_i) for p_i in partitions]
    agree = np.zeros(s_struct_fit.shape[0], dtype=np.float64)
    for vi, p_al in enumerate(aligned):
        agree += w_v[vi] * (p_al == ref).astype(np.float64)

    # 0.30 floor ensures rare classes retain Core anchors
    r_combined = np.clip(0.50 * s_struct_fit + 0.50 * agree, 0.30, 1.0)
    return w_v, r_combined


def _compute_tiers(anom_out: np.ndarray, p_conf_out: np.ndarray, s_out: np.ndarray) -> np.ndarray:
    """Assign sample-level OUTLIER / CORE / HALO / UNCERTAIN tiers."""
    return np.where(
        (anom_out >= 3.0) | (p_conf_out <= 0.03),
        "OUTLIER",
        np.where(s_out >= 0.72, "CORE", np.where(s_out >= 0.45, "HALO", "UNCERTAIN")),
    )


def _run_large_n_bipartite_path(
    X_arr: np.ndarray,
    *,
    k_regime: KRegime,
    k_target: int | None,
    seed: int,
    n_landmarks: int = 25000,
) -> RMTGLSResult:
    """O(N) scalable path for N > 1,500 using RMT SVD, conformal outlier scoring, SR-K, and SR-ABGC."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    n, _ = X_arr.shape

    gates = compute_mixed_feature_gates(X_arr)
    X_g = X_arr * gates[None, :]

    if n > n_landmarks:
        fit_idx = rng.choice(n, size=n_landmarks, replace=False)
        X_fit = X_g[fit_idx]
    else:
        fit_idx = None
        X_fit = X_g
    n_fit = X_fit.shape[0]

    Z_fit, anom_fit, p_conf_fit, s_struct_fit = _compute_large_n_outliers(X_fit, seed=seed)

    # K selection via SR-K (prevents K=2 collapse)
    if k_regime == "fixed_k" and k_target is not None:
        k_use = min(max(2, int(k_target)), max(2, n_fit - 1))
    else:
        k_res = estimate_stable_k(Z_fit, k_min=2, k_max=min(10, max(2, n_fit // 25)), seed=seed)
        k_use = k_res.best_k

    partitions = _build_large_n_views(X_fit, Z_fit, anom_fit, k_use, seed=seed)
    w_v, r_combined = _compute_view_agreement(partitions, s_struct_fit)

    model = run_sr_abgc(
        X_fit,
        partitions=partitions,
        view_weights=w_v,
        sample_reliabilities=r_combined,
        n_clusters=k_use,
        n_anchors=min(240, max(k_use * 4, n_fit // 4)),
        seed=seed,
    )

    if fit_idx is not None:
        labels = model.predict(X_g.astype(np.float32))
        anom_out = np.zeros(n, dtype=np.float64)
        anom_out[fit_idx] = anom_fit
        s_out = np.ones(n, dtype=np.float64)
        s_out[fit_idx] = r_combined
        p_conf_out = np.ones(n, dtype=np.float64)
        p_conf_out[fit_idx] = p_conf_fit
    else:
        labels = model.labels
        anom_out = anom_fit
        s_out = r_combined
        p_conf_out = p_conf_fit

    tiers = _compute_tiers(anom_out, p_conf_out, s_out)

    return RMTGLSResult(
        labels=labels,
        k_estimated=int(len(np.unique(labels))),
        anom_score=anom_out,
        s_scores=s_out,
        tiers=tiers,
        p_conf_inlier=p_conf_out,
        consensus_matrix=None,
        feature_weights=gates,
        r_null=1.5,
        is_null_like=False,
        regime_path="bipartite_anchor_O(N)",
        diagnostics={"n_anchors": model.n_anchors, "n_fit": n_fit, "M": len(partitions)},
        runtime_sec=float(time.perf_counter() - t0),
    )


def run_rmt_gls(
    X_proc: np.ndarray,
    *,
    k_regime: KRegime = "fixed_k",
    k_target: int | None = None,
    seed: int = 42,
    large_n_threshold: int = 1500,
) -> RMTGLSResult:
    """Execute unified RMT-GLS: dense RMT-spectral+GLS for N<=1500, O(N) SR-ABGC bipartite for N>1500."""
    X_arr = np.asarray(X_proc, dtype=np.float64)
    n, _ = X_arr.shape

    # Regime routing: N <= 1,500 uses exact O(N^2) dense RMT-spectral + Correlated-GLS
    # for high-D / small-N accuracy; N > 1,500 switches to O(N) SR-ABGC bipartite
    # anchor diffusion (with 25k-landmark streaming above 25k) to avoid O(N^2) cost.
    if n > large_n_threshold:
        return _run_large_n_bipartite_path(X_arr, k_regime=k_regime, k_target=k_target, seed=seed)

    res = run_dmsc_gls(X_arr, k_regime=k_regime, k_target=k_target, seed=seed)
    return RMTGLSResult(
        labels=res.labels,
        k_estimated=res.k_estimated,
        anom_score=res.anom_score,
        s_scores=res.s_scores,
        tiers=res.tiers,
        p_conf_inlier=res.p_conf_inlier,
        consensus_matrix=res.consensus_matrix,
        feature_weights=res.feature_weights,
        r_null=res.r_null,
        is_null_like=res.is_null_like,
        regime_path="dense_spectral_gls",
        diagnostics=res.diagnostics,
        runtime_sec=res.runtime_sec,
    )
