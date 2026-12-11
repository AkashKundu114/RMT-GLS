"""Zero-leakage Stage P2 preprocessing (impute non-finite + zero-variance filter + z-score)."""

from __future__ import annotations

import numpy as np

from .matrix_utils import sanitize_input


def standardize_stage_p2(X: np.ndarray) -> np.ndarray:
    """Impute non-finite entries with column median, drop zero-variance columns, and z-score."""
    # Unsupervised Stage-P2 preprocessing operates solely on X to guarantee zero label leakage
    X_arr = sanitize_input(X)
    sd = np.std(X_arr, axis=0)
    keep = sd > 1e-12
    if np.any(keep):
        X_arr = X_arr[:, keep]
        sd = sd[keep]
    else:
        sd = np.ones(X_arr.shape[1], dtype=np.float64)
    mu = np.mean(X_arr, axis=0)
    return (X_arr - mu) / np.maximum(sd, 1e-12)
