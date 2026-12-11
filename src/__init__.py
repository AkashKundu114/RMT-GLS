"""RMT-GLS Unified Consensus Clustering Suite."""

from .methods import (
    ConforGLSResult,
    DualLapEC,
    FittedMultiViewSVDModel,
    RMTGLSResult,
    SRABGCResult,
    fit_multiview_svd,
    run_confor_gls,
    run_rmt_gls,
    run_sr_abgc_pipeline,
)
from .runner import MethodResult, run_method

__all__ = [
    "DualLapEC",
    "ConforGLSResult",
    "run_confor_gls",
    "SRABGCResult",
    "run_sr_abgc_pipeline",
    "FittedMultiViewSVDModel",
    "fit_multiview_svd",
    "RMTGLSResult",
    "run_rmt_gls",
    "MethodResult",
    "run_method",
]
