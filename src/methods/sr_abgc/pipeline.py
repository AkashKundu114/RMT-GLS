"""SR-ABGC: Scalable Mixed-Gate + SR-K + Core-Anchor Bipartite Diffusion Consensus."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score

from ...common.matrix_utils import align_labels
from .bipartite_consensus import run_sr_abgc
from .k_estimator import estimate_stable_k
from .mixed_screening import compute_mixed_feature_gates

KRegime = Literal["fixed_k", "unknown_k"]


@dataclass
class SRABGCResult:
    labels: np.ndarray
    k_estimated: int
    sample_reliabilities: np.ndarray
    feature_gates: np.ndarray
    status: str = "SUCCESS"
    diagnostics: dict[str, Any] = field(default_factory=dict)
    runtime_sec: float = 0.0


def run_sr_abgc_pipeline(
    X_proc: np.ndarray,
    *,
    k_regime: KRegime = "fixed_k",
    k_target: int | None = None,
    seed: int = 42,
    n_landmarks: int = 25000,
) -> SRABGCResult:
    """Execute scalable SR-ABGC (Mixed Gates + SR-K + PF-Views + Core-Anchor Diffusion)."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    X_arr = np.asarray(X_proc, dtype=np.float64)
    n, d = X_arr.shape

    gates = compute_mixed_feature_gates(X_arr)
    X_g = X_arr * gates[None, :]

    if n > n_landmarks:
        fit_idx = rng.choice(n, size=n_landmarks, replace=False)
        X_fit = X_g[fit_idx]
    else:
        fit_idx = None
        X_fit = X_g

    n_fit = X_fit.shape[0]
    if d > 64 and n_fit > 64:
        X_emb = PCA(n_components=min(32, d, n_fit - 1), random_state=seed).fit_transform(X_fit)
    else:
        X_emb = X_fit

    if k_regime == "fixed_k" and k_target is not None:
        k_use = min(max(2, int(k_target)), max(2, n_fit - 1))
    else:
        k_res = estimate_stable_k(X_emb, k_min=2, k_max=min(10, max(2, n_fit // 25)), seed=seed)
        k_use = k_res.best_k

    # Generate 6 perturbation-safe view partitions
    partitions: list[np.ndarray] = []
    for v_i in range(4):
        lbl = MiniBatchKMeans(
            n_clusters=k_use, n_init=3, max_iter=80, batch_size=min(2048, n_fit), random_state=seed + 17 * v_i
        ).fit_predict(X_emb)
        partitions.append(lbl.astype(np.int64))
    for v_i in range(2):
        sub = rng.choice(n_fit, size=max(k_use * 2, int(0.85 * n_fit)), replace=False)
        km_s = KMeans(n_clusters=k_use, n_init=3, max_iter=60, random_state=seed + 97 + v_i).fit(X_emb[sub])
        partitions.append(km_s.predict(X_emb).astype(np.int64))

    # Concordance weights & sample support reliabilities
    m_v = len(partitions)
    w_v = np.zeros(m_v, dtype=np.float64)
    for i in range(m_v):
        aris = [adjusted_rand_score(partitions[i], partitions[j]) for j in range(m_v) if i != j]
        w_v[i] = max(0.05, float(np.mean(aris))) ** 1.4
    w_v /= max(1e-8, float(np.sum(w_v)))

    ref = partitions[int(np.argmax(w_v))]
    aligned = [align_labels(ref, p) for p in partitions]
    r_samp = np.zeros(n_fit, dtype=np.float64)
    for vi, p_al in enumerate(aligned):
        r_samp += w_v[vi] * (p_al == ref).astype(np.float64)
    r_samp = np.clip(r_samp, 0.10, 1.0)

    model = run_sr_abgc(
        X_fit,
        partitions=partitions,
        view_weights=w_v,
        sample_reliabilities=r_samp,
        n_clusters=k_use,
        n_anchors=min(240, max(k_use * 4, n_fit // 4)),
        seed=seed,
    )

    if fit_idx is not None:
        if d > 64 and n_fit > 64:
            pca = PCA(n_components=min(32, d, n_fit - 1), random_state=seed).fit(X_fit)
            X_full_emb = pca.transform(X_g)
            # Recompute centers in X_full_emb if needed, or predict in X_g
            labels = model.predict(X_g.astype(np.float32))
        else:
            labels = model.predict(X_g.astype(np.float32))
    else:
        labels = model.labels

    return SRABGCResult(
        labels=labels,
        k_estimated=int(len(np.unique(labels))),
        sample_reliabilities=r_samp,
        feature_gates=gates,
        diagnostics={"n_anchors": model.n_anchors, "n_fit": n_fit},
        runtime_sec=float(time.perf_counter() - t0),
    )
