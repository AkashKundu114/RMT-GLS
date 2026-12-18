# `RMT-GLS`: Dual-Scale Conformal GLS & Anchor-Bipartite Consensus Clustering

A unified, zero-label-leakage consensus clustering benchmark suite spanning **60 datasets** (**47 real-world cohorts + 13 synthetic stress suites**, from `N = 57` biomedical omics (`bladderbatch`) up to `N = 2,280,090` cybersecurity flows (`unsw_nb15`)).

---

## Unified Architecture (5 Methods)

`RMT-GLS` combines four consensus clustering methods into a single regime-adaptive pipeline:

| Method | Diagnosed Challenge & Core Contribution | Scaling | Module |
| --- | --- | --- | --- |
| **`DualLap-EC`** | Winsorized ([q0.005, q0.995]) MAD-contrast feature screening, dual-metric RBF (Euclidean, Cosine, Spearman) & mutual-kNN Laplacians, error/silhouette consensus | O(N²) | [`src/methods/dual_lap_ec/`](src/methods/dual_lap_ec/__init__.py) |
| **`MultiView-SVD`** | Multi-scale geometry views (L2, R²_1D, Laplacian, Quantile-Normal, PCA), IRLS view-weighted bipartite anchor SVD (`m <= 180`), inductive centroid assignment | O(N) | [`src/methods/multiview_svd/`](src/methods/multiview_svd/__init__.py) |
| **`SR-ABGC`** | Separate binary/continuous dispersion gates (`DeGSA-FS`), stability-calibrated `SR-K`, core-prioritized anchor bipartite diffusion (25,000-landmark streaming) | O(N) | [`src/methods/sr_abgc/`](src/methods/sr_abgc/__init__.py) |
| **`ConforGLS`** | Gavish-Donoho (2017) RMT shrinkage, 4-geometry conformal outlier engine (Q-res, `ECOD`, `iForest`, gated `LOF`), Km-ary debiased Correlated-GLS, pc-normal null gate | O(N²) | [`src/methods/confor_gls/`](src/methods/confor_gls/__init__.py) |
| **`RMT-GLS`** *(Proposed)* | **Regime-adaptive router at N = 1,500:**<br>• **Regime A (N ≤ 1,500):** Zero-leakage MNN batch deconfounding + conformal trimming + `DualLap-EC` views + RMT-OOB views + Ridge-GLS consensus<br>• **Regime B (N > 1,500):** O(N) mixed gates + 25,000-landmark RMT SVD + conformal scoring + `IRLS` bipartite SVD + `SR-ABGC` diffusion | O(N) / O(N²) | [`src/methods/rmt_gls/`](src/methods/rmt_gls/__init__.py) |

For exact mathematical formulations and pseudocode across all five algorithms, see [`ALGORITHMS.md`](ALGORITHMS.md).

---

## Audited 60-Dataset Benchmark Summary

All numbers below come directly from the raw CSV logs in [`results/`](results/README.md) (`seed=42`, `--max-n-dense 4000` for O(N²) methods).

### 1. Known-K (`fixed_k`)

**Paired Common-55 Subset (N ≤ 4,000, Friedman χ² = 22.2418, p = 0.0002):**
| Method | Mean ARI [95% Boot CI] | Median ARI | Mean NMI | Mean Runtime (s) | Holm p vs. `RMT-GLS` |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`RMT-GLS`** | **0.5195** [0.4130, 0.6267] | **0.5226** | **0.5395** | 2.499 | ref |
| `ConforGLS` | 0.4270 [0.3270, 0.5317] | 0.3505 | 0.4604 | 7.805 | 0.0465 |
| `MultiView-SVD` | 0.4259 [0.3252, 0.5296] | 0.2943 | 0.4591 | 2.652 | 0.0465 |
| `DualLap-EC` | 0.4235 [0.3203, 0.5303] | 0.2933 | 0.4625 | 4.414 | 0.0465 |
| `SR-ABGC` | 0.3292 [0.2400, 0.4203] | 0.1728 | 0.3594 | **2.414** | 9.84e-5 |

**All 60 Datasets (`fixed_k`):** `RMT-GLS` (**60/60**, **0.5102** Mean ARI, **0.5329** NMI, 3.113s) | `MultiView-SVD` (60/60, 0.4243 ARI, 0.4608 NMI, 2.702s, Holm p = 0.0166) | `SR-ABGC` (60/60, 0.3399 ARI, 0.3694 NMI, 2.675s, Holm p = 0.0001).

### 2. Estimated-K (`unknown_k`)

**Paired Common-55 Subset (N ≤ 4,000, Friedman χ² = 10.3863, p = 0.0344):**
| Method | Mean ARI [95% Boot CI] | Median ARI | Mean NMI | Mean Runtime (s) | Exact K Matches |
| --- | ---: | ---: | ---: | ---: | ---: |
| `DualLap-EC` | **0.4470** [0.3494, 0.5459] | **0.3708** | **0.4892** | 4.189 | **24 / 55** |
| **`RMT-GLS`** | 0.4268 [0.3241, 0.5287] | 0.3122 | 0.4818 | **1.373** | 20 / 55 |
| `MultiView-SVD` | 0.4180 [0.3192, 0.5192] | 0.3209 | 0.4443 | 6.726 | 21 / 55 |
| `ConforGLS` | 0.3885 [0.3011, 0.4790] | 0.2647 | 0.4587 | 3.731 | 18 / 55 |
| `SR-ABGC` | 0.3392 [0.2574, 0.4224] | 0.2646 | 0.3729 | 1.556 | 18 / 55 |

**All 60 Datasets (`unknown_k`):** `RMT-GLS` (**60/60**, **0.4245** ARI, **0.4808** NMI, 1.703s) | `MultiView-SVD` (60/60, 0.4084 ARI, 0.4474 NMI, 7.196s) | `SR-ABGC` (60/60, 0.3398 ARI, 0.3785 NMI, 1.657s).

### 3. External Baselines, Batch Stress, Outliers, & Component Ablations
- **12-Method External Baselines (n = 54 paired, [`external_baselines_comparison.csv`](results/external_baselines_comparison.csv)):** `RMT-GLS` Regime A Core (CSV key `DMSC_GLS`) achieves **0.5261 Mean / 0.5699 Median ARI** (Rank 3.38; Friedman p = 1.42e-26; Holm p ≤ 0.0133 vs. all 11 comparators).
- **12-Dataset Batch Stress ([`ablation_benchmarks.csv`](results/ablation_benchmarks.csv)):** `RMT-GLS` Regime A Core achieves **0.5978 Mean / 0.7568 Median ARI** (`fixed_k`) vs. **0.1541 / 0.1582** for `w/o Batch Gate` (`DMSC_no_batch`), with **42/42 exact zero-false-trigger ties** on clean real cohorts.
- **Outlier Detection (`EXP-02b`):** **1.00000** minimum outlier AUROC and **1.0000** inlier ARI across `exp02b_dense`, `exp02b_highdim`, and `exp02b_anchor`.
- **Peak Memory Scaling (N = 20,000, `synth_scale_20k`):** **1,216.2 MB** traced / **1,500.9 MB** OS Peak RSS in **9.45s** (`fixed_k`).

---

## Repository Structure

```text
├── src/                  # Core methods (each in its own folder under src/methods/) & Stage-P2 utils
├── data/                 # Manifest (60 datasets) & cohort download/synthetic generation scripts
├── scripts/              # Benchmark, ablation, and external-baseline runners
├── tests/                # Unit and integration tests (pytest, 13 checks)
├── results/              # Audited benchmark/ablation CSVs and markdown verification report
├── ALGORITHMS.md         # Exact mathematical formulations implemented in src/methods/
└── README.md             # Project overview and quick start
```

---

## Quick Start & Reviewer Reproduction Guide

**Requirements:** Python 3.11 or newer (`>=3.11`). All experiments use deterministic random seeds (`--seed 42`) and strictly unsupervised preprocessing (ground-truth labels `y` are never passed into `run_method()`).

```bash
# 1. Clone and install dependencies
git clone https://github.com/AkashKundu114/RMT-GLS.git
cd RMT-GLS
pip install -e ".[dev]"   # or: pip install -r requirements.txt

# 2. Run unit & integration verification tests (13 tests, ~65s)
python -m pytest tests/test_suite.py -v

# 3. Download/prepare the 47 real cohorts into data/cohorts/
python data/download_cohorts.py

# 4. Reproduce the 60-dataset benchmarks, ablations, and external baselines
python scripts/benchmark_suite.py --datasets all --regime fixed_k --seed 42 --max-n-dense 4000
python scripts/benchmark_suite.py --datasets all --regime unknown_k --seed 42 --max-n-dense 4000
python scripts/run_full_ablation.py --workers 4 --seed 42
python scripts/bench_external_baselines.py
```

*Provenance note on CSV identifiers:* In `results/external_baselines_comparison.csv` and `results/ablation_benchmarks.csv`, the `RMT-GLS` Regime A core (paired with `dmsc_anchor.py` above N = 1,500) is logged as `DMSC_GLS`, standalone `DualLap-EC*` / `ConforGLS*` comparators are logged as `DMS_EC` / `RC_GLS`, and the four direct ablations are logged as `DMSC_no_anchor`, `DMSC_no_batch`, `DMSC_no_gls`, and `DMSC_no_dms_views`. See [`results/README.md`](results/README.md) for a full file-by-file index, and [`DATASETS.md`](DATASETS.md) for the complete 60-dataset inventory.

### Default Architectural & Gate Thresholds (`Section III-B`)
- **Stage-0 Batch Detection (`Regime A`):** Strided detection columns $p_{\mathrm{det}} \le 2{,}000$; winsorized subsample $n_{\mathrm{sub}} = \min(n, 800)$; candidate pairs $(r_b, B) \in \{(1,2), (2,3), (2,4), (3,3)\}$; early exit requires min batch size $\ge \max(8, 0.08\,n_{\mathrm{sub}})$, $\mathrm{sil}_b \ge 0.62$, $\mathrm{frac}_{R^2} \ge 0.42$, orthogonal $k$-NN cross-batch mixing $\rho_{\mathrm{mix}} \ge 0.45$; **Gate A**: $\mathrm{sil}_b \ge 0.78 \land \mathrm{frac}_{R^2} \ge 0.45 \land \rho_{\mathrm{mix}} \ge 0.45$; **Gate B**: $\mathrm{sil}_b \ge 0.68 \land \mathrm{frac}_{R^2} \ge 0.55 \land \rho_{\mathrm{mix}} \ge 0.50 \land \bar{c}_{\mathrm{cov}} \ge 0.68$; anti-collapse excess $\Delta_{\mathrm{deconf}} \ge 0.04$; within-batch scale floor $\max(\sigma_b, 0.15)$.
- **Regime A Stages 1–4:** Conformal trim $w_i^{\mathrm{trim}} = \clip(s_i^{\mathrm{struct}}, 0.05, 1.0)$; $c_{\mathrm{ess}} = 0.08$ (known-$K$) / $0.25$ (estimated-$K$); uniform gate $\mathrm{CV} < 0.06$; minority factor $\propto n_{m,c}^{-0.30}$; $2.5\times$ boost to `DualLap-EC` views when $n \le 500 \land p/n \ge 20$; null gate $r_{\mathrm{null}} < 1.15$; tiers: `OUTLIER` ($p_i^{\mathrm{conf}} \le 0.08 \lor a_i \ge 3.0$), `CORE` ($s_{\mathrm{stab},i} \ge 0.70$), `HALO`.
- **Regime B (`N > 1,500`):** Cosine tail filter $\{i : a_i \le \max(4.5, q_{0.985}(a))\}$ (fallback to $n_{\mathrm{fit}}$ if $< \max(3\hat{K}, 50)$); diag.\ GMM cap $n_{\mathrm{fit}} \le 6{,}000$; view weights $\propto \max(0.05, \overline{\mathrm{ARI}}_v)^{1.4}$; reliability blend $r_i = \clip(0.50\,s_i^{\mathrm{struct}} + 0.50\,\mathrm{agree}_i, 0.30, 1.0)$; tiers: `OUTLIER` ($a_i \ge 3.0 \lor p_i^{\mathrm{conf}} \le 0.03$), `CORE` ($r_i \ge 0.72$), `HALO` ($0.45 \le r_i < 0.72$), `UNCERTAIN` ($r_i < 0.45$).

---

## Community & License

- **License:** [MIT License](LICENSE)
- **Citation:** [CITATION.cff](CITATION.cff)
- **Contributing:** [CONTRIBUTING.md](CONTRIBUTING.md)
- **Code of Conduct:** [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)
- **Security Policy:** [SECURITY.md](SECURITY.md)
