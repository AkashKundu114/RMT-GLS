# `DMSC-GLS` Unified Consensus Clustering Suite

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A standalone, reproducible benchmark suite containing the latest/best algorithms from both `NACC` and `SpecDual-EC` along with their unified formulation:

1. **`DMS_EC`** — *Dual-Scale Multi-Metric Spectral Ensemble Clustering* ([dms_ec.py](src/methods/dms_ec.py)): MAD-contrast + log-dispersion feature screening, dual-scale Euclidean/Cosine/Spearman spectral portfolio, and cached `est-K`.
2. **`RC_GLS`** — *RMT-Shrunk Conformal Generalized Least-Squares Consensus* ([rc_gls/](src/methods/rc_gls/pipeline.py)): Gavish–Donoho RMT shrinkage, $K_m$-ary symmetric-channel debiasing, shrinkage-regularized Correlated-GLS consensus, and dual-space conformal outlier/halo detection.
3. **`DMSC_GLS`** — *Dual-Scale Multi-Metric Spectral & Conformal GLS Consensus* ([dmsc_gls.py](src/methods/dmsc_gls.py)): Unified 4-stage method combining `RC_GLS`'s outlier-trimmed RMT/GLS consensus & null gating with `DMS_EC`'s winsorized MAD screening and non-Euclidean Cosine/Spearman spectral views.

## Installation

```bash
pip install -e ".[dev]"
```

## Datasets (`42` Real Cohorts + `13` Synthetic Generators)

- **`data/manifest.json`:** Metadata index for all `42` deduplicated real cohorts (`features.parquet`, `labels.csv`, `metadata.json`).
- **`data/synthetic/`:** `13` controlled synthetic generators (`v1`, `v2`, `v2_batch`, `v3`).
- **`data/cohorts/`** is excluded from Git due to size (~765 MB). Download and standardize all cohorts locally with:

```bash
python data/download_cohorts.py
```

## Quickstart

```bash
python -m pytest tests/test_suite.py -v
python scripts/benchmark_suite.py --regime fixed_k
python scripts/benchmark_suite.py --datasets all --regime unknown_k
```
