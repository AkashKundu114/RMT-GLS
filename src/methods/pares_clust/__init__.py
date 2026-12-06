"""PARES_ABGC package: SR-ABGC bipartite diffusion, SR-K, and mixed-modality feature gates."""

from .bipartite_consensus import SRABGCModel, run_sr_abgc
from .k_estimator import KSelectionResult, estimate_stable_k
from .mixed_screening import compute_mixed_feature_gates
from .pipeline import PARESABGCResult, run_pares_abgc

__all__ = [
    "SRABGCModel",
    "run_sr_abgc",
    "KSelectionResult",
    "estimate_stable_k",
    "compute_mixed_feature_gates",
    "PARESABGCResult",
    "run_pares_abgc",
]
