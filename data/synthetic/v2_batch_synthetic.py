"""Controlled multi-factor, block-structured, and nonlinear batch generators for Part B3 and Part C1."""

from __future__ import annotations

from typing import Any, Dict, Tuple
import numpy as np


def generate_synth_multifactor_batch(
    seed: int = 201,
    n_samples: int = 240,
    n_features: int = 300,
    n_informative: int = 40,
    n_classes: int = 3,
    n_batches: int = 4,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Multi-factor batch dataset (4 batches spanning a 2-factor orthogonal nuisance subspace)."""
    rng = np.random.default_rng(seed)
    counts = np.full(n_classes, n_samples // n_classes)
    counts[: n_samples % n_classes] += 1

    centers = rng.normal(0.0, 2.0, size=(n_classes, n_informative))
    X_sig = np.vstack([centers[c] + rng.normal(0.0, 0.70, size=(counts[c], n_informative)) for c in range(n_classes)])
    y = np.concatenate([np.full(counts[c], c, dtype=int) for c in range(n_classes)])
    X_noise = rng.normal(0.0, 1.0, size=(n_samples, n_features - n_informative))
    X = np.hstack([X_sig, X_noise])

    # Assign 4 batches using a 2x2 factorial design (factor A = lab, factor B = prep kit)
    # Slightly correlated with biological classes so naive PCA captures batch
    f_lab = np.array([1 if rng.random() < (0.35 + 0.15 * c) else -1 for c in y], dtype=np.float64)
    f_kit = np.array([1 if rng.random() < (0.65 - 0.15 * c) else -1 for c in y], dtype=np.float64)
    batch = ((f_lab > 0).astype(int) * 2 + (f_kit > 0).astype(int)).astype(int)

    # Equal-strength rank-2 orthogonal nuisance directions so pc1/pc2 ~ 1.0 (breaks rank-1 G5)
    v_lab = rng.normal(0.0, 1.55, size=n_features)
    v_kit = rng.normal(0.0, 1.50, size=n_features)
    X = X + np.outer(f_lab, v_lab) + np.outer(f_kit, v_kit)

    # Add moderate batch-specific multiplicative scale heterogeneity
    for b in range(n_batches):
        b_scale = rng.uniform(0.75, 1.45, size=n_features)
        mask = batch == b
        X[mask] = X[mask] * b_scale

    perm = rng.permutation(n_samples)
    return X[perm].astype(np.float64), y[perm].astype(int), {
        "name": "synth_multifactor_batch",
        "seed": seed,
        "n_batches": n_batches,
        "batch_labels": batch[perm].tolist(),
    }


def generate_synth_block_batch(
    seed: int = 202,
    n_samples: int = 240,
    n_features: int = 300,
    n_informative: int = 40,
    n_classes: int = 3,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Block-structured batch artifacts affecting correlated gene blocks across 3 batches."""
    rng = np.random.default_rng(seed)
    counts = np.full(n_classes, n_samples // n_classes)
    counts[: n_samples % n_classes] += 1

    centers = rng.normal(0.0, 2.0, size=(n_classes, n_informative))
    X_sig = np.vstack([centers[c] + rng.normal(0.0, 0.70, size=(counts[c], n_informative)) for c in range(n_classes)])
    y = np.concatenate([np.full(counts[c], c, dtype=int) for c in range(n_classes)])
    X_noise = rng.normal(0.0, 1.0, size=(n_samples, n_features - n_informative))
    X = np.hstack([X_sig, X_noise])

    batch = rng.integers(0, 3, size=n_samples)
    # Three contiguous/overlapping feature blocks shifted differently per batch
    b_edges = [0, n_features // 3, (2 * n_features) // 3, n_features]
    for b in range(3):
        mask = batch == b
        for blk in range(3):
            s0, s1 = b_edges[blk], b_edges[blk + 1]
            shift_val = rng.normal(0.0, 1.6, size=s1 - s0)
            scale_val = rng.uniform(0.6, 1.8, size=s1 - s0)
            X[mask, s0:s1] = X[mask, s0:s1] * scale_val + shift_val

    perm = rng.permutation(n_samples)
    return X[perm].astype(np.float64), y[perm].astype(int), {
        "name": "synth_block_batch",
        "seed": seed,
        "n_batches": 3,
        "batch_labels": batch[perm].tolist(),
    }


def generate_synth_nonlinear_batch(
    seed: int = 203,
    n_samples: int = 240,
    n_features: int = 300,
    n_informative: int = 40,
    n_classes: int = 3,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Nonlinear batch warp combining additive shift, multiplicative scale, and tanh saturation."""
    rng = np.random.default_rng(seed)
    counts = np.full(n_classes, n_samples // n_classes)
    counts[: n_samples % n_classes] += 1

    centers = rng.normal(0.0, 2.1, size=(n_classes, n_informative))
    X_sig = np.vstack([centers[c] + rng.normal(0.0, 0.70, size=(counts[c], n_informative)) for c in range(n_classes)])
    y = np.concatenate([np.full(counts[c], c, dtype=int) for c in range(n_classes)])
    X_noise = rng.normal(0.0, 1.0, size=(n_samples, n_features - n_informative))
    X = np.hstack([X_sig, X_noise])

    batch = np.array([int(rng.random() < (0.35 + 0.15 * c)) for c in y], dtype=int)
    mask1 = batch == 1
    shift1 = rng.normal(0.0, 1.3, size=n_features)
    scale1 = rng.uniform(0.65, 1.65, size=n_features)
    X[mask1] = np.tanh(0.45 * X[mask1]) * 2.4 * scale1 + 0.65 * X[mask1] * scale1 + shift1

    perm = rng.permutation(n_samples)
    return X[perm].astype(np.float64), y[perm].astype(int), {
        "name": "synth_nonlinear_batch",
        "seed": seed,
        "n_batches": 2,
        "batch_labels": batch[perm].tolist(),
    }
