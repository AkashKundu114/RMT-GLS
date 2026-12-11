"""Unified runner API for DualLap-EC, ConforGLS, SR-ABGC, MultiView-SVD, and RMT-GLS."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from .common.preprocessing import standardize_stage_p2
from .methods import DualLapEC, fit_multiview_svd, run_confor_gls, run_rmt_gls, run_sr_abgc_pipeline

MethodName = Literal["DualLap-EC", "ConforGLS", "SR-ABGC", "MultiView-SVD", "RMT-GLS"]


@dataclass
class MethodResult:
    """Standardized output container returned by :func:`run_method`."""

    method: str
    labels: np.ndarray
    k_estimated: int
    runtime_sec: float
    consensus_matrix: np.ndarray | None = None
    anom_score: np.ndarray | None = None
    p_conf_inlier: np.ndarray | None = None
    tiers: np.ndarray | None = None
    r_null: float | None = None
    is_null_like: bool | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def _build_conformal_result(
    method: MethodName,
    res: Any,
    extra: dict[str, Any] | None = None,
) -> MethodResult:
    """Construct a ``MethodResult`` from a conformal/regime-aware method output."""
    return MethodResult(
        method=method,
        labels=res.labels,
        k_estimated=int(res.k_estimated),
        runtime_sec=float(res.runtime_sec),
        consensus_matrix=res.consensus_matrix,
        anom_score=res.anom_score,
        p_conf_inlier=res.p_conf_inlier,
        tiers=res.tiers,
        r_null=float(res.r_null),
        is_null_like=bool(res.is_null_like),
        extra=res.diagnostics if extra is None else {**res.diagnostics, **extra},
    )


def run_method(
    method: MethodName,
    X_raw: np.ndarray,
    *,
    n_clusters: int | None = None,
    seed: int = 42,
    standardize: bool = True,
) -> MethodResult:
    """Run ``DualLap-EC``, ``ConforGLS``, ``SR-ABGC``, ``MultiView-SVD``, or ``RMT-GLS``."""
    # Apply unsupervised Stage-P2 standardization on X_raw alone to prevent label leakage
    X_proc = standardize_stage_p2(X_raw) if standardize else np.asarray(X_raw, dtype=np.float64)
    # Distinguish oracle fixed-K evaluation from automatic unknown-K estimation
    k_regime = "fixed_k" if n_clusters is not None else "unknown_k"

    if method == "DualLap-EC":
        model = DualLapEC(variant="full")
        model.fit(X_proc, n_clusters=n_clusters, seed=seed)
        labels = model.predict_labels()
        rel = model.get_reliability()
        return MethodResult(
            method=method,
            labels=labels,
            k_estimated=int(len(np.unique(labels))),
            runtime_sec=float(rel.get("runtime_sec", model.runtime_sec_)),
            consensus_matrix=rel.get("consensus_matrix"),
            extra={
                "pac": rel.get("pac"),
                "sil_consensus": rel.get("sil_consensus"),
                "q_score_k": rel.get("q_score_k"),
                "feature_weights": rel.get("feature_weights"),
            },
        )

    if method == "ConforGLS":
        res = run_confor_gls(X_proc, k_regime=k_regime, k_target=n_clusters, seed=seed)
        return _build_conformal_result(method, res)

    if method == "SR-ABGC":
        res = run_sr_abgc_pipeline(X_proc, k_regime=k_regime, k_target=n_clusters, seed=seed)
        return MethodResult(
            method=method,
            labels=res.labels,
            k_estimated=int(res.k_estimated),
            runtime_sec=float(res.runtime_sec),
            extra={**res.diagnostics, "feature_gates": res.feature_gates},
        )

    if method == "MultiView-SVD":
        t0 = time.perf_counter()
        fitted = fit_multiview_svd(
            dataset_id="run",
            X_dev=X_proc,
            fixed_k=n_clusters,
            k_range=(2, min(15, max(2, X_proc.shape[0] // 10))),
            seed=seed,
        )
        labels = fitted.train_labels
        return MethodResult(
            method=method,
            labels=labels,
            k_estimated=int(fitted.chosen_k),
            runtime_sec=float(time.perf_counter() - t0),
            extra={"view_weights": fitted.view_weights, "feature_scores": fitted.feature_scores},
        )

    if method == "RMT-GLS":
        res = run_rmt_gls(X_proc, k_regime=k_regime, k_target=n_clusters, seed=seed)
        return _build_conformal_result(
            method,
            res,
            extra={"regime_path": res.regime_path, "feature_weights": res.feature_weights},
        )

    raise ValueError(
        f"Unknown method {method!r}. Expected 'DualLap-EC', 'ConforGLS', 'SR-ABGC', 'MultiView-SVD', or 'RMT-GLS'."
    )
