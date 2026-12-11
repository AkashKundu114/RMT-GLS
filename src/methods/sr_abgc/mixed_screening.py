"""Mixed-type (continuous MAD/IQR + binary Bernoulli) dispersion feature gates for SR-ABGC."""

from __future__ import annotations

import numpy as np


def compute_mixed_feature_gates(X: np.ndarray, min_gate: float = 0.65) -> np.ndarray:
    """Compute bounded feature gates in [min_gate, 1.0] handling both continuous and binary/discrete columns."""
    n, d = X.shape
    if d <= 1:
        return np.ones(d, dtype=np.float64)

    gates = np.ones(d, dtype=np.float64)
    disp = np.zeros(d, dtype=np.float64)
    is_bin = np.zeros(d, dtype=bool)

    for j in range(d):
        col = X[:, j]
        uniq = np.unique(col[: min(n, 200)])
        if len(uniq) <= 3:
            is_bin[j] = True
            p_pos = float(np.mean(col > float(np.median(col))))
            disp[j] = 2.0 * float(np.sqrt(max(0.0, p_pos * (1.0 - p_pos))))
        else:
            med = float(np.median(col))
            mad = float(np.median(np.abs(col - med))) * 1.4826
            iqr = float(np.percentile(col, 75) - np.percentile(col, 25)) * 0.7413
            q_lo, q_hi = np.percentile(col, [2.5, 97.5])
            trimmed = col[(col >= q_lo) & (col <= q_hi)]
            tstd = float(np.std(trimmed)) if len(trimmed) > 2 else float(np.std(col))
            disp[j] = 0.5 * max(mad, iqr) + 0.5 * tstd

    # Normalize binary and continuous dispersion separately because Bernoulli and MAD/IQR scales differ
    for mask in (~is_bin, is_bin):
        if not np.any(mask):
            continue
        vals = disp[mask]
        med_v = float(np.median(vals))
        sd_v = float(np.std(vals)) + 1e-6
        z = (vals - med_v) / sd_v
        sig = 1.0 / (1.0 + np.exp(-np.clip(z, -5.0, 5.0)))
        gates[mask] = min_gate + (1.0 - min_gate) * sig

    return np.clip(gates, min_gate, 1.0).astype(np.float64)
