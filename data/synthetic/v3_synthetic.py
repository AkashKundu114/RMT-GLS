"""Four brand-new controlled held-out synthetic datasets (disjoint from MP1/MP2)."""

from __future__ import annotations

from typing import Callable, Dict, Tuple
import numpy as np


def make_synth_v3_sparse(seed: int = 301) -> Tuple[np.ndarray, np.ndarray]:
    """Ultra-sparse informative features (36 / 1200) across 4 mildly imbalanced clusters."""
    rng = np.random.default_rng(seed)
    counts = [70, 60, 50, 40]
    y = np.concatenate([np.full(c, i, dtype=int) for i, c in enumerate(counts)])
    n, p = len(y), 1200
    X = rng.normal(0.0, 1.0, size=(n, p))
    for i in range(4):
        X[y == i, i * 9 : (i + 1) * 9] += rng.normal(2.3, 0.35, size=(int(np.sum(y == i)), 9))
    perm = rng.permutation(n)
    return X[perm], y[perm]


def make_synth_v3_heavytail(seed: int = 302) -> Tuple[np.ndarray, np.ndarray]:
    """Student-t (df=2.0) heavy-tail noise + multiplicative sample-norm distortion U(0.3, 3.0)."""
    rng = np.random.default_rng(seed)
    n_per = 70
    y = np.repeat(np.arange(3, dtype=int), n_per)
    n, p = len(y), 700
    X = rng.standard_t(df=2.0, size=(n, p)) * 0.55
    for i in range(3):
        X[y == i, i * 18 : (i + 1) * 18] += 2.6
    scales = rng.uniform(0.3, 3.0, size=(n, 1))
    X = X * scales
    perm = rng.permutation(n)
    return X[perm], y[perm]


def make_synth_v3_imbalanced(seed: int = 303) -> Tuple[np.ndarray, np.ndarray]:
    """6:1 imbalanced 5-class omics matrix ([90, 60, 45, 30, 15]) with log-normal skew."""
    rng = np.random.default_rng(seed)
    counts = [90, 60, 45, 30, 15]
    y = np.concatenate([np.full(c, i, dtype=int) for i, c in enumerate(counts)])
    n, p = len(y), 500
    X = rng.normal(0.0, 0.9, size=(n, p))
    for i in range(5):
        X[y == i, i * 12 : (i + 1) * 12] += 2.1
    # Apply mild monotone non-linear skew to continuous measurements
    X = np.sign(X) * (np.abs(X) ** 1.15)
    perm = rng.permutation(n)
    return X[perm], y[perm]


def make_synth_v3_nonlinear(seed: int = 304) -> Tuple[np.ndarray, np.ndarray]:
    """Nonlinear trigonometric/radial 3-cluster latent structure + 105 noisy dimensions."""
    rng = np.random.default_rng(seed)
    n = 200
    p = 120
    counts = [70, 65, 65]
    y = np.concatenate([np.full(c, i, dtype=int) for i, c in enumerate(counts)])
    X = rng.normal(0.0, 0.85, size=(n, p))
    radii = [0.8, 2.6, 4.6]
    for i, r in enumerate(radii):
        mask = y == i
        m = int(np.sum(mask))
        theta = rng.uniform(0.0, 2.0 * np.pi, size=m)
        phi = rng.uniform(-np.pi / 2.0, np.pi / 2.0, size=m)
        lat = np.column_stack([
            r * np.cos(theta) * np.cos(phi),
            r * np.sin(theta) * np.cos(phi),
            r * np.sin(phi),
        ])
        for b in range(5):
            X[mask, b * 3 : (b + 1) * 3] = lat + rng.normal(0.0, 0.18, size=(m, 3))
    perm = rng.permutation(n)
    return X[perm], y[perm]


V3_SYNTHETIC_GENERATORS: Dict[str, Callable[[], Tuple[np.ndarray, np.ndarray]]] = {
    "synth_v3_sparse": make_synth_v3_sparse,
    "synth_v3_heavytail": make_synth_v3_heavytail,
    "synth_v3_imbalanced": make_synth_v3_imbalanced,
    "synth_v3_nonlinear": make_synth_v3_nonlinear,
}
