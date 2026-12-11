# RMT-GLS: Random-Matrix-Whitened Dual-Scale Conformal GLS & Anchor-Bipartite Consensus

A unified, zero-label-leakage consensus clustering benchmark suite covering **60 datasets** (**47 real-world cohorts + 13 synthetic stress suites**, from $N=42$ biomedical omics up to $N=2{,}280{,}090$ cybersecurity flows).

---

## Team Contributions & Unified Architecture

`RMT-GLS` synthesizes four complementary clustering architectures developed by the team into a single regime-adaptive pipeline:

| Method | Contributor | Core Contribution | Scaling | Module |
| --- | --- | --- | --- | --- |
| **`DualLap-EC`** | **Trinankur Guha** | Winsorized MAD + dispersion feature screening, dual-metric RBF (Euclidean, Cosine, Spearman) & mutual-$k$NN Laplacians, error-weighted consensus | $O(N^2)$ | [`src/methods/dual_lap_ec.py`](src/methods/dual_lap_ec.py) |
| **`ConforGLS`** | **Akash Kundu** | Marchenko–Pastur RMT shrinkage, dual-space conformal outlier/inlier calibration ($s_{\text{struct}}, p_{\text{conf}}$), OOB switching instability, $K_m$-ary debiased GLS consensus, and $pc$-normal null gating | $O(N^2)$ | [`src/methods/confor_gls/`](src/methods/confor_gls/__init__.py) |
| **`SR-ABGC`** | **Anubhab Naskar** | Mixed continuous/binary dispersion feature gates, SR-$K$ stability-calibrated $K$ selection, and core-anchor bipartite diffusion with 25,000-landmark streaming | $O(N)$ | [`src/methods/sr_abgc/`](src/methods/sr_abgc/__init__.py) |
| **`MultiView-SVD`** | **Rupankar Ghatak** | Multi-scale geometry views (quantile, Laplacian, PCA), IRLS view-weighted bipartite SVD, and inductive out-of-sample assignment | $O(N)$ | [`src/methods/multiview_svd.py`](src/methods/multiview_svd.py) |
| **`RMT-GLS`** | **Akash Kundu** *(Unified)* | **Regime-adaptive synthesis of all 4 methods:**<br>• $N \le 1{,}500$: RMT-whitened OOB views, dual-metric RBF/mutual-$k$NN Laplacians, conformal trimming, batch MNN deconfounding, and debiased GLS consensus<br>• $N > 1{,}500$: $O(N)$ RMT SVD + IRLS multi-view fusion + conformal core-anchor bipartite diffusion | $O(N)$ / $O(N^2)$ | [`src/methods/rmt_gls.py`](src/methods/rmt_gls.py) |

---

## 60-Dataset Benchmark Summary

Evaluated across all **47 cohorts + 13 synthetic datasets** (`seed=42`, `--max-n-dense 4000` for $O(N^2)$ methods).

### 1. Known-$K$ (`fixed_k`)

**Common 55-Dataset Subset ($N \le 4{,}000$, paired across all 5 methods):**
| Method | Mean ARI | Mean NMI | Mean Runtime (s) |
| --- | ---: | ---: | ---: |
| **`RMT-GLS`** | **0.5195** | **0.5395** | 2.4985 |
| `ConforGLS` | 0.4270 | 0.4604 | 7.8049 |
| `MultiView-SVD` | 0.4259 | 0.4591 | 2.6518 |
| `DualLap-EC` | 0.4235 | 0.4625 | 4.4145 |
| `SR-ABGC` | 0.3292 | 0.3594 | **2.4141** |

**All 60 Datasets (`fixed_k`):** `RMT-GLS` (**60/60**, **0.5102** ARI, **0.5329** NMI, 3.113s) | `MultiView-SVD` (60/60, 0.4243 ARI, 0.4608 NMI, 2.702s) | `SR-ABGC` (60/60, 0.3399 ARI, 0.3694 NMI, 2.675s).

### 2. Estimated-$K$ (`unknown_k`)

**Common 55-Dataset Subset ($N \le 4{,}000$, paired across all 5 methods):**
| Method | Mean ARI | Mean NMI | Mean Runtime (s) |
| --- | ---: | ---: | ---: |
| `DualLap-EC` | **0.4470** | **0.4892** | 4.1886 |
| **`RMT-GLS`** | 0.4268 | 0.4818 | **1.3733** |
| `MultiView-SVD` | 0.4180 | 0.4443 | 6.7263 |
| `ConforGLS` | 0.3885 | 0.4587 | 3.7314 |
| `SR-ABGC` | 0.3392 | 0.3729 | 1.5559 |

**All 60 Datasets (`unknown_k`):** `RMT-GLS` (**60/60**, **0.4245** ARI, **0.4808** NMI, 1.703s) | `MultiView-SVD` (60/60, 0.4084 ARI, 0.4474 NMI, 7.196s) | `SR-ABGC` (60/60, 0.3398 ARI, 0.3785 NMI, 1.657s).

---

## Quick Start

For complete mathematical formulations, equations, and step-by-step algorithms of all five methods, see [`ALGORITHMS.md`](ALGORITHMS.md).

```powershell
# Run verification tests (13 tests)
python -m pytest tests/test_suite.py -v

# Run 5-way benchmark on default 5 datasets
python scripts/benchmark_suite.py

# Run full 60-dataset benchmark (with incremental saves and O(N^2) dense cap)
python scripts/benchmark_suite.py --datasets all --regime fixed_k --max-n-dense 4000 --out results/benchmark_all_60.csv
python scripts/benchmark_suite.py --datasets all --regime unknown_k --resume --out results/benchmark_all_60_unknown_k.csv
```
