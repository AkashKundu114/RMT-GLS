"""Deterministic held-out synthetic dataset generators (Part A & Part B/C stress suites)."""

from __future__ import annotations

from typing import Any, Dict, Tuple
import numpy as np


def generate_synth_highdim_tnoise(
    seed: int = 101,
    n_samples: int = 200,
    n_features: int = 600,
    n_informative: int = 45,
    n_classes: int = 4,
    df_t: float = 3.0,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """High-dimensional cohort with heavy-tailed Student-t correlated & independent noise."""
    rng = np.random.default_rng(seed)
    counts = np.full(n_classes, n_samples // n_classes)
    counts[: n_samples % n_classes] += 1

    centers = rng.normal(0.0, 2.0, size=(n_classes, n_informative))
    X_sig_list, y_list = [], []
    for c in range(n_classes):
        X_c = centers[c] + rng.normal(0.0, 0.75, size=(counts[c], n_informative))
        X_sig_list.append(X_c)
        y_list.append(np.full(counts[c], c, dtype=int))
    X_sig = np.vstack(X_sig_list)
    y = np.concatenate(y_list)

    n_noise = n_features - n_informative
    n_corr = n_noise // 2
    n_indep = n_noise - n_corr
    z_lat = rng.standard_t(df_t, size=(n_samples, 4)) * 0.7
    loadings = rng.normal(0.0, 0.7, size=(4, n_corr))
    X_corr = z_lat @ loadings + rng.normal(0.0, 1.0, size=(n_samples, n_corr))
    X_indep = rng.standard_t(df_t, size=(n_samples, n_indep)) * 0.9

    X = np.hstack([X_sig, X_corr, X_indep])
    perm_rows = rng.permutation(n_samples)
    perm_cols = rng.permutation(n_features)
    X = X[perm_rows][:, perm_cols]
    y = y[perm_rows]

    inv_cols = np.argsort(perm_cols)
    meta = {
        "name": "synth_highdim_tnoise",
        "seed": seed,
        "n_informative": n_informative,
        "df_t": df_t,
        "informative_indices": inv_cols[:n_informative].tolist(),
    }
    return X.astype(np.float64), y.astype(int), meta


def generate_synth_imbalanced_omics(
    seed: int = 102,
    n_features: int = 400,
    n_informative: int = 40,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Imbalanced 4-class high-dimensional cohort ([100, 60, 30, 15], n=205)."""
    rng = np.random.default_rng(seed)
    counts = [100, 60, 30, 15]
    n_samples = sum(counts)
    n_classes = len(counts)

    centers = rng.normal(0.0, 2.1, size=(n_classes, n_informative))
    X_sig_list, y_list = [], []
    for c, cnt in enumerate(counts):
        sd = 0.65 + 0.12 * c
        X_sig_list.append(centers[c] + rng.normal(0.0, sd, size=(cnt, n_informative)))
        y_list.append(np.full(cnt, c, dtype=int))
    X_sig = np.vstack(X_sig_list)
    y = np.concatenate(y_list)

    X_noise = rng.normal(0.0, 1.15, size=(n_samples, n_features - n_informative))
    X = np.hstack([X_sig, X_noise])

    perm_rows = rng.permutation(n_samples)
    perm_cols = rng.permutation(n_features)
    X = X[perm_rows][:, perm_cols]
    y = y[perm_rows]

    inv_cols = np.argsort(perm_cols)
    meta = {
        "name": "synth_imbalanced_omics",
        "seed": seed,
        "class_counts": counts,
        "n_informative": n_informative,
        "informative_indices": inv_cols[:n_informative].tolist(),
    }
    return X.astype(np.float64), y.astype(int), meta


def generate_synth_nonlinear_manifold(
    seed: int = 103,
    n_samples: int = 210,
    n_features: int = 250,
    n_informative: int = 30,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Three-class nonlinear radial/quadratic informative subspace + isotropic noise."""
    rng = np.random.default_rng(seed)
    counts = [70, 70, 70]
    X_sig_list, y_list = [], []
    for c in range(3):
        theta = rng.uniform(0, 2 * np.pi, size=counts[c])
        r = (1.2 + 1.6 * c) + rng.normal(0.0, 0.30, size=counts[c])
        z1 = r * np.cos(theta)
        z2 = r * np.sin(theta)
        z3 = 0.8 * (c - 1) + rng.normal(0.0, 0.35, size=counts[c])
        # Embed latent 3D concentric/separated structure nonlinearly into n_informative features
        proj = rng.normal(0.0, 0.5, size=(6, n_informative))
        basis = np.column_stack([z1, z2, z3, z1 ** 2 - z2 ** 2, np.sin(z1), np.cos(z2)])
        Xc = basis @ proj + rng.normal(0.0, 0.45, size=(counts[c], n_informative))
        X_sig_list.append(Xc)
        y_list.append(np.full(counts[c], c, dtype=int))

    X_sig = np.vstack(X_sig_list)
    y = np.concatenate(y_list)
    X_noise = rng.normal(0.0, 1.0, size=(n_samples, n_features - n_informative))
    X = np.hstack([X_sig, X_noise])

    perm_rows = rng.permutation(n_samples)
    perm_cols = rng.permutation(n_features)
    X = X[perm_rows][:, perm_cols]
    y = y[perm_rows]

    inv_cols = np.argsort(perm_cols)
    meta = {
        "name": "synth_nonlinear_manifold",
        "seed": seed,
        "n_informative": n_informative,
        "informative_indices": inv_cols[:n_informative].tolist(),
    }
    return X.astype(np.float64), y.astype(int), meta


HELDOUT_SYNTHETIC_GENERATORS = {
    "synth_highdim_tnoise": generate_synth_highdim_tnoise,
    "synth_imbalanced_omics": generate_synth_imbalanced_omics,
    "synth_nonlinear_manifold": generate_synth_nonlinear_manifold,
}
