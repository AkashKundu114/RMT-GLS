"""Deterministic synthetic dataset generators for NACC benchmarking."""

from __future__ import annotations

from typing import Any, Dict, Tuple
import numpy as np


def generate_synth_sparse_highdim(
    seed: int = 42,
    n_samples: int = 180,
    n_features: int = 500,
    n_informative: int = 30,
    n_classes: int = 4,
    noise_std: float = 0.65,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """High-dimensional sparse-signal dataset with correlated & heavy noise features.

    Only ``n_informative`` features carry cluster signal; remaining features are
    a mix of correlated nuisance dimensions and independent Gaussian noise.
    """
    rng = np.random.default_rng(seed)
    counts = np.full(n_classes, n_samples // n_classes)
    counts[: n_samples % n_classes] += 1

    centers = rng.normal(0.0, 2.2, size=(n_classes, n_informative))
    X_sig_list = []
    y_list = []
    for c in range(n_classes):
        X_c = centers[c] + rng.normal(0.0, noise_std, size=(counts[c], n_informative))
        X_sig_list.append(X_c)
        y_list.append(np.full(counts[c], c, dtype=int))

    X_sig = np.vstack(X_sig_list)
    y = np.concatenate(y_list)

    n_noise = n_features - n_informative
    # Half pure high-variance Gaussian noise, half correlated latent nuisance
    n_corr = n_noise // 2
    n_indep = n_noise - n_corr
    z_lat = rng.normal(0.0, 1.0, size=(n_samples, 5))
    loadings = rng.normal(0.0, 0.8, size=(5, n_corr))
    X_corr = z_lat @ loadings + rng.normal(0.0, 1.2, size=(n_samples, n_corr))
    X_indep = rng.normal(0.0, 1.5, size=(n_samples, n_indep))

    X = np.hstack([X_sig, X_corr, X_indep])
    perm_rows = rng.permutation(n_samples)
    perm_cols = rng.permutation(n_features)
    X = X[perm_rows][:, perm_cols]
    y = y[perm_rows]

    inv_cols = np.argsort(perm_cols)
    informative_idx = inv_cols[:n_informative].tolist()

    meta = {
        "name": "synth_sparse_highdim",
        "seed": seed,
        "n_informative": n_informative,
        "informative_indices": informative_idx,
        "noise_std": noise_std,
    }
    return X.astype(np.float64), y.astype(int), meta


def generate_synth_batch_shift(
    seed: int = 43,
    n_samples: int = 240,
    n_features: int = 300,
    n_informative: int = 40,
    n_classes: int = 3,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Multi-batch dataset with additive & multiplicative technical batch effects."""
    rng = np.random.default_rng(seed)
    counts = np.array([90, 80, 70]) if n_samples == 240 and n_classes == 3 else np.full(n_classes, n_samples // n_classes)
    if counts.sum() != n_samples:
        counts = np.full(n_classes, n_samples // n_classes)
        counts[: n_samples % n_classes] += 1

    centers = rng.normal(0.0, 2.0, size=(n_classes, n_informative))
    X_sig_list, y_list = [], []
    for c in range(n_classes):
        X_sig_list.append(centers[c] + rng.normal(0.0, 0.75, size=(counts[c], n_informative)))
        y_list.append(np.full(counts[c], c, dtype=int))
    X_sig = np.vstack(X_sig_list)
    y = np.concatenate(y_list)
    X_noise = rng.normal(0.0, 1.1, size=(n_samples, n_features - n_informative))
    X = np.hstack([X_sig, X_noise])

    # Assign 2 batches balanced slightly asymmetrically across classes
    batch = np.zeros(n_samples, dtype=int)
    for idx in range(n_samples):
        p_b1 = 0.35 if y[idx] == 0 else (0.50 if y[idx] == 1 else 0.65)
        batch[idx] = int(rng.random() < p_b1)

    batch_shift = rng.normal(0.0, 1.35, size=n_features)
    batch_scale = rng.uniform(0.7, 1.6, size=n_features)
    mask_b1 = batch == 1
    X[mask_b1] = X[mask_b1] * batch_scale + batch_shift

    perm_rows = rng.permutation(n_samples)
    X = X[perm_rows]
    y = y[perm_rows]
    batch = batch[perm_rows]

    meta = {
        "name": "synth_batch_shift",
        "seed": seed,
        "n_informative": n_informative,
        "batch_labels": batch.tolist(),
    }
    return X.astype(np.float64), y.astype(int), meta


def generate_synth_hetero_reliability(
    seed: int = 44,
    n_samples: int = 210,
    n_features: int = 200,
    n_informative: int = 35,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Three-cluster dataset with deliberately heterogeneous cluster reliability.

    - Cluster 0: tight, well-separated core (high reliability)
    - Cluster 1: moderate dispersion, partial overlap with Cluster 2 (halo-rich)
    - Cluster 2: diffuse cluster + planted boundary/outlier samples (fragile)
    """
    rng = np.random.default_rng(seed)
    n_c = [70, 70, 70] if n_samples == 210 else [n_samples // 3] * 3
    if sum(n_c) != n_samples:
        n_c[-1] += n_samples - sum(n_c)

    c0 = np.zeros(n_informative)
    c0[:12] = 3.2
    c1 = np.zeros(n_informative)
    c1[12:24] = 2.0
    c2 = np.zeros(n_informative)
    c2[12:24] = 0.55
    c2[24:] = 1.35

    X0 = c0 + rng.normal(0.0, 0.40, size=(n_c[0], n_informative))
    X1 = c1 + rng.normal(0.0, 0.85, size=(n_c[1], n_informative))
    X2 = c2 + rng.normal(0.0, 1.25, size=(n_c[2], n_informative))
    # Inject 8 boundary/outlier samples into Cluster 2
    n_out = min(8, n_c[2] // 4)
    X2[:n_out] = 0.5 * (c1 + c2) + rng.normal(0.0, 1.8, size=(n_out, n_informative))

    X_sig = np.vstack([X0, X1, X2])
    y = np.concatenate([np.zeros(n_c[0], dtype=int), np.ones(n_c[1], dtype=int), np.full(n_c[2], 2, dtype=int)])
    X_noise = rng.normal(0.0, 1.0, size=(n_samples, n_features - n_informative))
    X = np.hstack([X_sig, X_noise])

    perm_rows = rng.permutation(n_samples)
    X = X[perm_rows]
    y = y[perm_rows]

    meta = {
        "name": "synth_hetero_reliability",
        "seed": seed,
        "n_informative": n_informative,
        "cluster_regimes": {"0": "tight_core", "1": "moderate_overlap", "2": "diffuse_fragile"},
    }
    return X.astype(np.float64), y.astype(int), meta


SYNTHETIC_GENERATORS = {
    "synth_sparse_highdim": generate_synth_sparse_highdim,
    "synth_batch_shift": generate_synth_batch_shift,
    "synth_hetero_reliability": generate_synth_hetero_reliability,
}
