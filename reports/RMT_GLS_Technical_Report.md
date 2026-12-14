# `RMT-GLS` Verified Technical Report & Reproducibility Summary

**Scope:** Unified 5-method benchmark across **60 datasets** (**47 real cohorts** + **13 synthetic stress suites**, $N = 57$ to $2{,}280{,}090$), external literature baselines, batch-stress evaluations, `EXP-02b` outlier detection, and component ablations (`seed=42`, `--max-n-dense 4000`).  
**Audited Sources:** [`results/benchmark_all_60.csv`](../results/benchmark_all_60.csv), [`results/benchmark_all_60_unknown_k.csv`](../results/benchmark_all_60_unknown_k.csv), [`results/external_baselines_comparison.csv`](../results/external_baselines_comparison.csv), [`results/ablation_benchmarks.csv`](../results/ablation_benchmarks.csv), verified by [`paper_tmlr/verify_benchmarks.py`](../paper_tmlr/verify_benchmarks.py).

---

## 1. Unified 5-Method Architecture

1. **`DualLap-EC`** ([`src/methods/dual_lap_ec.py`](../src/methods/dual_lap_ec.py)): $[q_{0.005}, q_{0.995}]$ winsorization, MAD-contrast feature gates, Robust Euclidean/Cosine/Spearman RBF and mutual-$k$NN Laplacians, error/silhouette consensus.
2. **`MultiView-SVD`** ([`src/methods/multiview_svd.py`](../src/methods/multiview_svd.py)): Multi-scale geometry bank, IRLS bipartite anchor SVD ($m \le 180$), LOO-ARI spectral fusion, $O(N K p)$ inductive centroid assignment.
3. **`SR-ABGC`** ([`src/methods/sr_abgc/`](../src/methods/sr_abgc/__init__.py)): Separate continuous/Bernoulli dispersion gating (`DeGSA-FS`), `SR-K` stability $K$ estimator, $25{,}000$-landmark core-anchor bipartite label diffusion.
4. **`ConforGLS`** ([`src/methods/confor_gls/`](../src/methods/confor_gls/__init__.py)): Gavish–Donoho (2017) optimal Frobenius shrinkage, 4-geometry conformal outlier scoring ($Q$-residual, `ECOD`, `IsolationForest`, gated `LOF`), $K_m$-ary debiased Ridge-ESS Correlated-GLS, $pc$-normal unimodal null gate.
5. **`RMT-GLS` *(Main Unified Framework)*** ([`src/methods/rmt_gls.py`](../src/methods/rmt_gls.py)):
   - **Regime A ($N \le 1{,}500$):** Zero-leakage MNN orthogonal-subspace batch detection & harmonization (with anti-collapse verification) + conformal dual-space outlier trimming + `DualLap-EC` views + RMT-OOB views + Ridge-GLS consensus + $pc$-normal null gate.
   - **Regime B ($N > 1{,}500$):** Mixed dispersion gates + $25{,}000$-landmark Rank-32 `TruncatedSVD` + 3-geometry conformal scoring + `SR-K` + IRLS bipartite anchor SVD + `SR-ABGC` core-anchor diffusion + $O(N K p)$ inductive assignment.

---

## 2. Verified Main Benchmark Results

### Primary 5-Way Benchmark (Common-55 Paired, $N \le 4{,}000$)
| Regime | Method | Mean ARI [95% CI] | Med ARI | Mean NMI | Mean Time (s) | Holm $p$ vs. `RMT-GLS` |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `fixed_k` | **`RMT-GLS`** | **0.5195** [0.4130, 0.6267] | **0.5226** | **0.5395** | 2.499 | ref |
| `fixed_k` | `ConforGLS` | 0.4270 [0.3270, 0.5317] | 0.3505 | 0.4604 | 7.805 | 0.0465 |
| `fixed_k` | `MultiView-SVD` | 0.4259 [0.3252, 0.5296] | 0.2943 | 0.4591 | 2.652 | 0.0465 |
| `fixed_k` | `DualLap-EC` | 0.4235 [0.3203, 0.5303] | 0.2933 | 0.4625 | 4.414 | 0.0465 |
| `fixed_k` | `SR-ABGC` | 0.3292 [0.2400, 0.4203] | 0.1728 | 0.3594 | **2.414** | $9.84 \times 10^{-5}$ |
| `unknown_k` | `DualLap-EC` | **0.4470** [0.3494, 0.5459] | **0.3708** | **0.4892** | 4.189 | 0.8453 |
| `unknown_k` | **`RMT-GLS`** | 0.4268 [0.3241, 0.5287] | 0.3122 | 0.4818 | **1.373** | ref |
| `unknown_k` | `MultiView-SVD` | 0.4180 [0.3192, 0.5192] | 0.3209 | 0.4443 | 6.726 | 0.8453 |
| `unknown_k` | `ConforGLS` | 0.3885 [0.3011, 0.4790] | 0.2647 | 0.4587 | 3.731 | 0.8699 |
| `unknown_k` | `SR-ABGC` | 0.3392 [0.2574, 0.4224] | 0.2646 | 0.3729 | 1.556 | 0.2159 |

- **Full-60 (`fixed_k`, up to `unsw_nb15` $N=2{,}280{,}090$):** `RMT-GLS` **0.5102** (3.113s) vs. `MultiView-SVD` 0.4243 (2.702s, Holm $p = 0.0166$) and `SR-ABGC` 0.3399 (2.675s, Holm $p = 0.0001$).
- **Full-60 (`unknown_k`):** `RMT-GLS` **0.4245** (1.703s) vs. `MultiView-SVD` 0.4084 (7.196s) and `SR-ABGC` 0.3398 (1.657s).

### External Baselines, Batch Stress, Outliers, & Component Ablations
- **12-Method External Baselines ($n = 54$ paired):** `RMT-GLS (Core)` (`DMSC_GLS`) **0.5261 Mean / 0.5699 Median ARI**, Rank **3.38**, `13` 1st-place wins, Friedman $\chi^2 = 150.1020, p = 1.42 \times 10^{-26}$, all Holm $p \le 0.0133$.
- **12-Dataset Batch Stress (`fixed_k`):** `RMT-GLS (Core)` **0.5978 Mean / 0.7568 Median ARI** vs. `w/o Batch Gate` **0.1541 / 0.1582**, with **42/42 exact zero-false-trigger ties** across all unshifted real cohorts.
- **`EXP-02b` Outliers:** **1.00000** outlier AUROC and **1.0000** inlier ARI across `exp02b_dense`, `exp02b_highdim`, and `exp02b_anchor`.
- **Peak Memory (`synth_scale_20k`, $N=20{,}000$):** **1,216.2 MB** traced / **1,500.9 MB** OS Peak RSS in **9.45s**.
- **Direct Component Ablations (`fixed_k`, $n=55$):** Removing DualLap views drops ARI by **$-0.0540$** (Holm $p = 0.0002$); removing Batch Gate drops **$-0.0598$** overall and **$-0.4437$** on batch suites; removing GLS Debias drops **$-0.0030$** (`fixed_k`) and **$-0.0309$** (`unknown_k`, $n=54$); removing Anchor Routing drops **$-0.0002$** while nearly doubling total runtime (`246.23s` vs. `126.98s`).

---

## 3. Reproducibility Verification

Run [`python paper_tmlr/verify_benchmarks.py`](../paper_tmlr/verify_benchmarks.py) and `python -m pytest tests/test_suite.py -v` (13/13 checks pass) to independently confirm all numbers, figures, and zero-leakage input checks.
