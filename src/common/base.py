"""Common interface for all clustering methods and baselines."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional
import numpy as np


class ClusteringMethod(ABC):
    """Unified interface ensuring fair comparison across NACC and baselines."""

    name: str = "base"

    def __init__(self, **kwargs: Any) -> None:
        self.params = dict(kwargs)
        self.labels_: Optional[np.ndarray] = None
        self.reliability_: Dict[str, Any] = {}
        self.runtime_sec_: float = 0.0

    @abstractmethod
    def fit(self, X: np.ndarray, n_clusters: int, seed: int = 42, **kwargs: Any) -> "ClusteringMethod":
        """Fit clustering model on matrix ``X`` with target ``n_clusters`` and ``seed``."""

    def predict_labels(self) -> np.ndarray:
        """Return 1D integer cluster labels of shape ``(n_samples,)``."""
        if self.labels_ is None:
            raise RuntimeError(f"{self.name}: must call fit() before predict_labels().")
        return self.labels_.copy()

    def get_reliability(self) -> Dict[str, Any]:
        """Return reliability metadata (consensus matrix, sample scores, feature weights, etc.)."""
        return dict(self.reliability_)
