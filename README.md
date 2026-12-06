# `DMSC-ABGC` Unified Consensus Clustering Suite

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A standalone, reproducible benchmark suite uniting the latest/best algorithms from `SpecDual-EC`, `NACC / CERTIS-Q`, and `PARES-CLUST`:

1. **`DMS_EC`** — *Dual-Scale Multi-Metric Spectral Ensemble Clustering* ([dms_ec.py](src/methods/dms_ec.py)): MAD-contrast + log-dispersion feature screening, dual-scale Euclidean/Cosine/Spearman spectral portfolio, and cached `est-K`.
2. **`RC_GLS`** — *RMT-Shrunk Conformal Generalized Least-Squares Consensus* ([rc_gls/](src/methods/rc_gls/pipeline.py)): Gavish–Donoho RMT shrinkage, $K_m$-ary symmetric-channel debiasing, shrinkage-regularized Correlated-GLS consensus, and dual-space conformal outlier/halo detection.
3. **`PARES_ABGC`** — *Perturbation-Aware Mixed-Gate & Anchor-Bipartite Graph Consensus* ([pares_abgc/](src/methods/pares_abgc/pipeline.py)): `DeGSA-FS` mixed continuous/binary dispersion gates, `SR-K` stability-calibrated $K$ selection, and $O(N)$ `SR-ABGC` Core-Anchor Bipartite Diffusion.
4. **`DMSC_ABGC`** — *Dual-Scale Multi-Metric Spectral, Conformal GLS & Anchor-Bipartite Graph Consensus* ([dmsc_abgc.py](src/methods/dmsc_abgc.py)): Regime-adaptive unified method:
   - **$N \le 1{,}500$:** Dual-space conformal outlier trimming, winsorized MAD screening, Cosine/Spearman RBF & mutual-$k$NN Laplacians, RMT-whitened OOB views, and $K_m$-ary debiased Correlated-GLS consensus.
   - **$N > 1{,}500$:** $O(N)$ RMT SVD + conformal outlier scoring, mixed continuous/binary `DeGSA-FS` gates, `SR-K`, and `SR-ABGC` Core-Anchor Bipartite Diffusion (`25,000`-landmark streaming for $N > 25{,}000$).

## Quickstart

```bash
pip install -e ".[dev]"
python data/download_cohorts.py        # Rebuilds 42 real cohorts into data/cohorts/
python -m pytest tests/test_suite.py -v
python scripts/benchmark_suite.py --regime fixed_k
```
