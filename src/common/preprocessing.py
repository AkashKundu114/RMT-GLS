"""Zero-leakage Stage P2 preprocessing (impute non-finite + zero-variance filter + z-score)."""

from __future__ import annotations

import numpy as np


def standardize_stage_p2(X: np.ndarray) -> np.ndarray:
    """Impute non-finite entries with column median, drop zero-variance columns, and z-score."""
    X_arr = np.asarray(X, dtype=np.float64).copy()
    if X_arr.ndim != 2:
        raise ValueError(f"Expected 2D array, got {X_arr.shape}")
    if not np.isfinite(X_arr).all():
        col_med = np.nanmedian(np.where(np.isfinite(X_arr), X_arr, np.nan), axis=0)
        col_med = np.where(np.isfinite(col_med), col_med, 0.0)
        rows, cols = np.where(~np.isfinite(X_arr))
        X_arr[rows, cols] = col_med[cols]
    sd = np.std(X_arr, axis=0)
    keep = sd > 1e-12
    if np.any(keep):
        X_arr = X_arr[:, keep]
        sd = sd[keep]
    else:
        sd = np.ones(X_arr.shape[1], dtype=np.float64)
    mu = np.mean(X_arr, axis=0)
    return (X_arr - mu) / np.maximum(sd, 1e-12)
