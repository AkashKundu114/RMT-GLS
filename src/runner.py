"""Unified runner API for DMS_EC, RC_GLS, PARES_ABGC, and DMSC_ABGC."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from .common.preprocessing import standardize_stage_p2
from .methods import (
    DualScaleMultiMetricSpectral,
    run_dmsc_abgc,
    run_pares_abgc,
    run_rc_gls,
)

MethodName = Literal["DMS_EC", "RC_GLS", "PARES_ABGC", "DMSC_ABGC"]


@dataclass
class MethodResult:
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


def run_method(
    method: MethodName,
    X_raw: np.ndarray,
    *,
    n_clusters: int | None = None,
    seed: int = 42,
    standardize: bool = True,
) -> MethodResult:
    """Run ``DMS_EC``, ``RC_GLS``, ``PARES_ABGC``, or ``DMSC_ABGC``."""
    X_proc = standardize_stage_p2(X_raw) if standardize else np.asarray(X_raw, dtype=np.float64)

    if method == "DMS_EC":
        model = DualScaleMultiMetricSpectral(variant="full")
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

    if method == "RC_GLS":
        k_regime = "fixed_k" if n_clusters is not None else "unknown_k"
        res = run_rc_gls(X_proc, k_regime=k_regime, k_target=n_clusters, seed=seed)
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
            extra=res.diagnostics,
        )

    if method == "PARES_ABGC":
        k_regime = "fixed_k" if n_clusters is not None else "unknown_k"
        res = run_pares_abgc(X_proc, k_regime=k_regime, k_target=n_clusters, seed=seed)
        return MethodResult(
            method=method,
            labels=res.labels,
            k_estimated=int(res.k_estimated),
            runtime_sec=float(res.runtime_sec),
            extra={**res.diagnostics, "feature_gates": res.feature_gates},
        )

    if method == "DMSC_ABGC":
        k_regime = "fixed_k" if n_clusters is not None else "unknown_k"
        res = run_dmsc_abgc(X_proc, k_regime=k_regime, k_target=n_clusters, seed=seed)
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
            extra={**res.diagnostics, "regime_path": res.regime_path, "feature_weights": res.feature_weights},
        )

    raise ValueError(
        f"Unknown method {method!r}. Expected 'DMS_EC', 'RC_GLS', 'PARES_ABGC', or 'DMSC_ABGC'."
    )
