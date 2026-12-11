"""RMT-GLS Unified Consensus Clustering Suite."""

from .methods import (
    ConforGLSResult,
    FittedPRISMNACCModel,
    ParesClustResult,
    RMTGLSResult,
    SpecDual,
    fit_prism_nacc,
    run_confor_gls,
    run_pares_clust,
    run_rmt_gls,
)
from .runner import MethodResult, run_method

__all__ = [
    "SpecDual",
    "ConforGLSResult",
    "run_confor_gls",
    "ParesClustResult",
    "run_pares_clust",
    "FittedPRISMNACCModel",
    "fit_prism_nacc",
    "RMTGLSResult",
    "run_rmt_gls",
    "MethodResult",
    "run_method",
]
