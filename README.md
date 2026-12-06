# `AdaptiveSpec` Unified Consensus Clustering Suite

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A standalone, reproducible benchmark suite uniting the latest/best algorithms from `SpecDual-EC`, `NACC / CERTIS-Q`, and `PARES-CLUST`:

1. **`SpecDual`** ([spec_dual.py](src/methods/spec_dual.py)) — *Dual-Scale Multi-Metric Spectral Consensus*: MAD-contrast + log-dispersion feature screening, dual-scale Euclidean/Cosine/Spearman spectral portfolio, and cached `est-K`.
2. **`ConforGLS`** ([confor_gls/](src/methods/confor_gls/pipeline.py)) — *Conformal RMT-Shrunk Generalized Least-Squares Consensus*: Gavish–Donoho RMT shrinkage, $K_m$-ary symmetric-channel debiasing, shrinkage-regularized Correlated-GLS consensus, and dual-space conformal outlier/halo detection.
3. **`ParesClust`** ([pares_clust/](src/methods/pares_clust/pipeline.py)) — *Perturbation-Aware Anchor-Bipartite Consensus*: `DeGSA-FS` mixed continuous/binary dispersion gates, `SR-K` stability-calibrated $K$ selection, and $O(N)$ `SR-ABGC` Core-Anchor Bipartite Diffusion.
4. **`AdaptiveSpec`** ([adaptive_spec.py](src/methods/adaptive_spec.py)) — *Dynamic Regime-Adaptive Spectral, Conformal GLS & Anchor-Bipartite Consensus*:
   - **$N \le 1{,}500$:** Dual-space conformal outlier trimming, winsorized MAD screening, Cosine/Spearman RBF & mutual-$k$NN Laplacians, RMT-whitened OOB views, and $K_m$-ary debiased Correlated-GLS consensus.
   - **$N > 1{,}500$:** $O(N)$ RMT SVD + conformal outlier scoring, mixed continuous/binary `DeGSA-FS` gates, `SR-K`, and `SR-ABGC` Core-Anchor Bipartite Diffusion (`25,000`-landmark streaming for $N > 25{,}000$).

## Quickstart

```bash
pip install -e ".[dev]"
python data/download_cohorts.py        # Rebuilds real cohorts into data/cohorts/
python -m pytest tests/test_suite.py -v
python scripts/benchmark_suite.py --regime fixed_k
```
