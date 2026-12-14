> **Historical Archive Notice:** This report documents an earlier pre-refactor prototype snapshot (`AdaptiveSpec` / `SpecDual` / `ParesClust`). For the current unified 5-method benchmark suite and TMLR manuscript results, see [`RMT_GLS_Technical_Report.md`](../RMT_GLS_Technical_Report.md) and [`paper_tmlr/main.pdf`](../../paper_tmlr/main.pdf).

# Comprehensive Technical Report: `AdaptiveSpec` & Unified Consensus Clustering Suite

**Repository:** `RMT-GLS` (historical pre-refactor snapshot)
**Date:** 2026-12-06  
**Scope:** Synthesis, Architecture, Dataset Inventory (`47` Real Cohorts + `13` Synthetic = `60` Datasets), Ensemble Techniques, Reference Baselines, and Verified Multi-Regime Rankings across `SpecDual`, `ConforGLS`, `ParesClust`, and `AdaptiveSpec`.

---

## 1. Executive Summary

High-dimensional biomedical omics ($p \gg n$), noisy clinical tabular cohorts, and million-row vision/cyber datasets expose distinct failure modes in standard consensus clustering:
1. **Evolutionary wrapper overfitting:** Earlier NACC 1.0 GA/PSO wrappers anti-correlated with true ARI on low-signal omics and failed to generalize to held-out cohorts.
2. **Dense $O(n^2)/O(n^3)$ bottlenecks:** Spectral and co-association methods (`SpecDual`, `ConforGLS`) time out or consume excessive memory when $n > 3{,}000$.
3. **Outlier & batch confounding:** Gross outliers and technical batch shifts inflate consensus instability while collapsing true biological ARI.
4. **Mixed-modality & $K=2$ collapse:** Raw Silhouette scoring systematically collapses unknown-$K$ selection to $K=2$, and continuous-only screening distorts mixed continuous/binary tabular data.

To resolve all four challenges without label leakage, the pre-refactor architecture unified three specialized algorithms—**`SpecDual`**, **`ConforGLS`**, and **`ParesClust`**—into **`AdaptiveSpec`**.

---

## 2. Primary Methods

| Method ID | Scientific Name | Module | Target Regime & Core Innovation |
| :--- | :--- | :--- | :--- |
| **`SpecDual`** | *Dual-Scale Multi-Metric Spectral Consensus* (formerly `SpecDual-EC` / `DMS_EC`) | [spec_dual.py](../src/methods/spec_dual.py) | $p \gg n$ omics & heavy-tailed arrays; `[q0.5%, q99.5%]` winsorization, MAD/log-dispersion gates, Cosine/Spearman RBF + mutual-$k$NN Laplacians, cached `est-K`. |
| **`ConforGLS`** | *Conformal RMT-Shrunk Generalized Least-Squares Consensus* (formerly `CERTIS-Q` / `RC_GLS`) | [confor_gls/](../src/methods/confor_gls/pipeline.py) | Noisy/contaminated cohorts; Gavish–Donoho RMT shrinkage, dual-space conformal outlier/halo engine, $K_m$-ary symmetric-channel debiasing, Correlated-GLS weights, `pc-normal` null gate. |
| **`ParesClust`** | *Perturbation-Aware Anchor-Bipartite Consensus* (formerly `PARES-CLUST` / `PARES_ABGC`) | [pares_clust/](../src/methods/pares_clust/pipeline.py) | Large-$N$ ($10\text{k}$–$2.28\text{M}$) & mixed continuous/binary data; `DeGSA-FS` mixed gates, `SR-K` stability $K$-estimator, $O(N)$ `SR-ABGC` Core-Anchor Bipartite Diffusion. |
| **`AdaptiveSpec`** *(Unified)* | *Regime-Adaptive Spectral, Conformal GLS & Anchor-Bipartite Consensus* (formerly `DMSC_ABGC`) | [adaptive_spec.py](../src/methods/adaptive_spec.py) | **All regimes:** Routes $N \le 1{,}500$ through dense Spectral + Conformal GLS (`dmsc_gls.py`) and $N > 1{,}500$ through $O(N)$ RMT SVD + Conformal Outlier Scoring + `SR-K` + `SR-ABGC` (`25,000`-landmark streaming for $N > 25{,}000$). |

### Regime-Adaptive Architecture (`AdaptiveSpec`)

```mermaid
flowchart TD
    X["Unlabeled Input X (n x p)"] --> P2["Zero-Leakage Stage P2 Standardization"]
    P2 --> CHECK{"n <= 1,500 ?"}
    CHECK -->|"Yes (Dense High-D Omics)"| D1["Conformal Outlier Engine (Q-res + ECOD + iForest + LOF)"]
    D1 --> D2["Inlier-Trimmed Winsorized MAD Screening"]
    D2 --> D3["Cosine/Spearman RBF + Mutual-kNN + RMT-Whitened OOB Views"]
    D3 --> D4["K_m-ary Debiased Correlated-GLS + 0.30-Power Minority Balancing"]
    D4 --> D5["Diffused Spectral Extraction + pc-normal Null Gate"]

    CHECK -->|"No (Large-N > 1,500)"| L1["Mixed Continuous/Binary DeGSA-FS Gates"]
    L1 --> L2["RMT TruncatedSVD + O(N log N) Conformal Outlier Engine (s_struct)"]
    L2 --> L3["SR-K Estimator (unknown_k) + Diverse Euclidean/Cosine/GMM Views"]
    L3 --> L4["SR-ABGC O(N * M_anch) Bipartite Diffusion (0.6*s_struct + 0.4*agree Core Anchors)"]
    L4 --> L5["Inductive Streaming Prediction (N > 25,000)"]
```

---

## 3. Ensemble Techniques & Mathematical Components

1. **Dual-Scale Multi-Metric Spectral Portfolio (`SpecDual` / `AdaptiveSpec`):**
   - *Global RBF Normalized Laplacians (`L_sym`)* on Winsorized-Euclidean, Pearson/Cosine, and Spearman Rank (top `1,500` active features) across mid/high eigenvector bands (`d_mid`, `d_hi`), recovering sparse and heavy-tailed modes.
   - *Zelnik–Manor Self-Tuning Mutual-$k$NN Laplacians* (`knn_k_frac = 0.06`) at `[k, k+2]` with Ng–Jordan–Weiss row-normalization, preserving local manifold topology.
   - *Doubly-Centered Similarity-PCA + Ward* views for convex clusters.
2. **$K_m$-ary Symmetric-Channel Debiasing & Correlated-View GLS (`ConforGLS` / `AdaptiveSpec`):**
   - Models co-association entries $A_{m,ij}$ with preservation gain $\kappa_{m,ij} = \rho_{mi}\rho_{mj}$ and collision offset $\gamma_{m,ij} = (1-\kappa_{m,ij}) b_m$, forming debiased estimates $\hat{T}_{m,ij} = (A_{m,ij}-\gamma_{m,ij})/\kappa_{m,ij}$.
   - Solves shrinkage-regularized Correlated-View GLS (`Sigma_reg = 0.65*Sigma + 0.35*diag(Sigma) + 1e-4*I` with ESS penalty) via `SLSQP` for BLUE view weights, paired with `0.30`-power inverse cluster-size minority balancing.
3. **Dual-Space Conformal Outlier & Halo Engine (`ConforGLS` / `AdaptiveSpec`):**
   - Fuses Wilson–Hilferty cube-root stabilized $Q$-residuals, multi-scale `ECOD`, Subspace `IsolationForest`, and gated `LOF` against a MAD-trimmed pseudo-inlier calibration fence to output `anom_score`, `p_conf_inlier`, and `Core`/`Halo`/`Uncertain`/`Outlier` tiers.
4. **`SR-ABGC` Sparse Core-Anchor Bipartite Diffusion (`ParesClust` / `AdaptiveSpec`):**
   - Replaces $O(N^2)$ co-association matrices with a sparse $N \times M_{\text{anch}}$ bipartite graph ($M_{\text{anch}} \le 240$, $k_{\text{nn}} = 8$) anchored on high-reliability Core points (`0.60 * s_struct + 0.40 * agree`), diffusing soft cluster posteriors over border/uncertain points in $O(N \cdot M_{\text{anch}})$.
5. **Unsupervised $K$-Selection & Null Gating:**
   - Uses `SR-K` (cross-validated 20th-percentile Tibshirani–Walther prediction strength + bootstrap ARI + 2nd-order log-inertia elbow) for large-$N$ cohorts, cached `sil_geom + sil_cons*(1 - 0.5*pac)` for small-$N$ spectral cohorts, and `pc-normal` spectral null ratio `r_null` for unimodal rejection.

---

## 4. Reference Methods & Baselines

External baselines evaluated in [method_ranking_summary.csv](../results/method_ranking_summary.csv) across `55` datasets (`42` cohorts + `13` synthetic):
- **Classical Single-View:** `kmeans`, `agglomerative` (Ward), `gmm` (Gaussian Mixture), `spectral` (RBF/kNN spectral), `hdbscan` (density-based, `unknown_k`).
- **Consensus & High-D Literature Comparators:**
  - `monti_cc` — Monti et al. (2003) resampling consensus clustering.
  - `sc3_bulk` — Kiselev et al. (2017) SC3 bulk adaptation (Euclidean/Pearson/Spearman Laplacians + consensus).
  - `safe_hc` — Yang et al. (2019) SAFE clustering (CSPA + MCLA hypergraph/hierarchical consensus).
  - `cohirf_ref` — CoHiRF (arXiv:2502.00380) random subspace hierarchical consensus.

---

## 5. Complete Dataset Inventory (`47` Real Cohorts + `13` Synthetic = `60` Datasets)

All real cohorts are standardized into `data/cohorts/<id>/` (`features.parquet`, `labels.csv`, `metadata.json`) and indexed in [data/manifest.json](../data/manifest.json).

### 5.1 Real Cohorts (`47` Total)
| Cohort ID | $n$ | $p$ | $K$ | Source | Lineage |
| :--- | ---: | ---: | ---: | :--- | :--- |
| `leukemia_golub` | 72 | 7,129 | 2 | Core / OpenML 45090 | NACC / SpecDual / NACC.zip |
| `srbct_khan` | 83 | 2,308 | 4 | Core / OpenML 45101 | NACC / SpecDual / NACC.zip |
| `dlbcl_shipp` | 77 | 5,469 | 2 | Core / OpenML 45088 | NACC / SpecDual |
| `colon_alon` | 62 | 2,000 | 2 | Core / OpenML 45087 | NACC / SpecDual / NACC.zip |
| `breast_chin` | 118 | 22,215 | 2 | Core (`datamicroarray`) | NACC |
| `prostate_singh` | 102 | 12,600 | 2 | Core / OpenML 45099 | NACC / SpecDual / NACC.zip |
| `lung_bhattacharjee` | 203 | 12,600 | 5 | Core / OpenML 45093 | NACC / SpecDual / NACC.zip |
| `lung_gordon` | 181 | 12,533 | 2 | Core (`datamicroarray`) | NACC |
| `mll_armstrong` | 72 | 12,582 | 3 | Core / OpenML 45097 | NACC / SpecDual |
| `gcm_ramaswamy` | 190 | 16,063 | 14 | Core / OpenML 1106 | NACC |
| `lymphoma3_alizadeh` | 66 | 4,026 | 3 | Core / OpenML 45094 | NACC / SpecDual |
| `tcga_pancan_uci401` | 801 | 20,531 | 5 | Core / UCI 401 | NACC |
| `cns_pomeroy` | 60 | 7,129 | 2 | Core / OpenML 45086 | NACC / SpecDual |
| `wine` | 178 | 13 | 3 | Expanded / sklearn | NACC |
| `breast_cancer_wdbc` | 569 | 30 | 2 | Expanded / sklearn | NACC / SpecDual |
| `digits_10c` | 1,797 | 64 | 10 | Expanded / sklearn | NACC |
| `dermatology` | 366 | 34 | 6 | Expanded / OpenML 35 | NACC / SpecDual |
| `ionosphere` | 351 | 34 | 2 | Expanded / OpenML 59 | NACC |
| `arrhythmia` | 452 | 279 | 13 | Expanded / OpenML 5 | NACC |
| `thyroid_ann` | 3,772 | 21 | 3 | Expanded / OpenML 40497 | NACC |
| `breast_vantveer` | 97 | 24,188 | 2 | OpenML 45085 | SpecDual v2 |
| `gli` | 85 | 22,283 | 2 | OpenML 45089 | SpecDual v2 |
| `ovarian` | 253 | 15,154 | 2 | OpenML 45098 | SpecDual v2 |
| `smk` | 187 | 19,993 | 2 | OpenML 45100 | SpecDual v2 |
| `arcene` | 200 | 10,000 | 2 | OpenML 1458 | SpecDual v2 |
| `parkinsons` | 195 | 22 | 2 | OpenML 1488 | SpecDual v2 |
| `bladderbatch` | 57 | 22,283 | 3 | `brentp/combat.py` | SpecDual v2 |
| `lymphoma9` | 96 | 4,026 | 9 | OpenML 45095 | SpecDual v3 |
| `mice_protein` | 1,080 | 83 | 8 | OpenML 40966 | SpecDual v3 |
| `chemo_taxane` | 159 | 61,359 | 2 | OpenML 1085 | SpecDual v3 |
| `ap_colon_lung` | 412 | 10,935 | 2 | OpenML 1126 (GEMLeR) | SpecDual v3 |
| `ap_ovary_lung` | 324 | 10,935 | 2 | OpenML 1140 (GEMLeR) | SpecDual v3 |
| `ap_ovary_kidney` | 458 | 10,935 | 2 | OpenML 1149 (GEMLeR) | SpecDual v3 |
| `ap_prostate_ovary` | 267 | 10,935 | 2 | OpenML 1152 (GEMLeR) | SpecDual v3 |
| `ap_prostate_lung` | 195 | 10,935 | 2 | OpenML 1155 (GEMLeR) | SpecDual v3 |
| `ap_lung_kidney` | 386 | 10,935 | 2 | OpenML 1163 (GEMLeR) | SpecDual v3 |
| `ap_breast_prostate` | 413 | 10,935 | 2 | OpenML 1122 (GEMLeR) | SpecDual v3 |
| `ap_breast_kidney` | 604 | 10,935 | 2 | OpenML 1158 (GEMLeR) | SpecDual v3 |
| `lung_gse31210` | 226 | 24 | 2 | OpenML 1412 | SpecDual v3 |
| `ecoli` | 336 | 7 | 8 | OpenML 39 | SpecDual v3 |
| `qsar_biodeg` | 1,055 | 41 | 2 | OpenML 1494 | SpecDual v3 |
| `mol_promoters` | 106 | 228 | 2 | OpenML 164 | SpecDual v3 |
| `har` | 10,299 | 561 | 6 | UCI #240 | PARES-CLUST |
| `covertype` | 581,012 | 54 | 7 | UCI #31 (`sklearn`) | PARES-CLUST |
| `dry_bean` | 13,611 | 16 | 7 | UCI #602 | PARES-CLUST |
| `cifar10` | 60,000 | 384 | 10 | CIFAR-10 + DINOv2 ViT-S/14 | PARES-CLUST |
| `unsw_nb15` | 2,280,090 | 43 | 2 | HuggingFace `Mouwiya/UNSW-NB15` | PARES-CLUST |

### 5.2 Synthetic Generators (`13` Total, `data/synthetic/`)
- **v1 (`v1_synthetic.py`):** `synth_sparse_highdim`, `synth_batch_shift`, `synth_hetero_reliability`
- **v2 (`v2_synthetic.py`):** `synth_highdim_tnoise`, `synth_imbalanced_omics`, `synth_nonlinear_manifold`
- **v2 Batch Stress (`v2_batch_synthetic.py`):** `synth_multifactor_batch`, `synth_block_batch`, `synth_nonlinear_batch`
- **v3 (`v3_synthetic.py`):** `synth_v3_sparse`, `synth_v3_heavytail`, `synth_v3_imbalanced`, `synth_v3_nonlinear`

---

## 6. Verified Rankings & Experimental Results

### 6.1 4-Method Head-to-Head Ranking Across Small & Large-$N$ Cohorts (`fixed_k`, `seed=42`)
From [updated_ranking_47cohorts.csv](../results/updated_ranking_47cohorts.csv):

#### A. Small / High-D Cohorts (`6` cohorts: `leukemia_golub`, `srbct_khan`, `wine`, `breast_cancer_wdbc`, `mice_protein`, `synth_v3_heavytail`)
| Rank | Method | Mean Rank | Mean ARI | Mean NMI | Mean Runtime |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **#1** | **`AdaptiveSpec`** | **2.25** | 0.5847 | 0.5962 | 0.65s |
| **#2** | `ConforGLS` | 2.42 | 0.5630 | 0.5801 | 1.08s |
| **#3** | `SpecDual` | 2.50 | **0.5942** | **0.6134** | 0.43s |
| **#4** | `ParesClust` | 2.83 | 0.4051 | 0.4278 | **0.26s** |

#### B. Large-$N$ Cohorts (`5` cohorts: `dry_bean`, `har`, `cifar10`, `covertype`, `unsw_nb15`)
| Rank | Method | Mean Rank | Mean ARI | Mean NMI | Mean Runtime |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **#1** | **`ParesClust`** | **1.40** | **0.4572** | **0.4791** | **1.72s** |
| **#2** | `AdaptiveSpec` | 1.60 | 0.3977 | 0.4630 | 2.72s |

#### C. Overall `AdaptiveSpec` vs. `ParesClust` (`11` cohorts combined)
| Rank | Method | Mean Rank | Mean ARI | Mean NMI | Mean Runtime |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **#1** | **`AdaptiveSpec`** | **1.45** | **0.4997** | **0.5356** | 1.59s |
| **#2** | `ParesClust` | 1.55 | 0.4288 | 0.4511 | **0.92s** |

#### D. Per-Dataset Breakdown (`11` cohorts)
| Dataset | $n$ | `SpecDual` ARI | `ConforGLS` ARI | `ParesClust` ARI | `AdaptiveSpec` ARI |
| :--- | ---: | :---: | :---: | :---: | :---: |
| `leukemia_golub` | 72 | 0.2379 | 0.1398 | **0.2646** | 0.1398 |
| `srbct_khan` | 83 | **0.2392** | 0.0322 | 0.0341 | 0.0322 |
| `wine` | 178 | 0.8538 | **0.9011** | 0.8636 | 0.8858 |
| `breast_cancer_wdbc` | 569 | 0.4708 | 0.7989 | 0.6710 | **0.8116** |
| `mice_protein` | 1,080 | **0.7778** | 0.5059 | 0.1900 | 0.6390 |
| `synth_v3_heavytail` | 210 | 0.9857 | **1.0000** | 0.4073 | **1.0000** |
| `dry_bean` | 13,611 | — | — | 0.6579 | **0.6846** (`0.56s`) |
| `har` | 10,299 | — | — | 0.3250 | **0.3668** (`1.82s`) |
| `cifar10` (DINOv2) | 60,000 | — | — | **0.8526** (`2.28s`) | 0.8002 (`4.27s`) |
| `covertype` | 581,012 | — | — | **0.0651** (`1.20s`) | 0.0454 (`1.93s`) |
| `unsw_nb15` | 2,280,090 | — | — | **0.3852** (`4.01s`) | 0.0916 (`5.00s`) |

### 6.2 12-Method Reference Comparison Across `55` Datasets (`42` Cohorts + `13` Synthetic)
From [method_ranking_summary.csv](../results/method_ranking_summary.csv) (comparing the dense `DMSC_GLS` core of `AdaptiveSpec` against `RC_GLS`/`ConforGLS`, `DMS_EC`/`SpecDual`, and `9` external baselines):

| Rank | Method | $N_{\text{ds}}$ | Mean Rank | 1st Wins | Top-3 | All-55 Med ARI | Cohort-42 Med ARI | Batch-4 Med ARI | Total Time (s) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| **#1** | **`DMSC_GLS` (`AdaptiveSpec` core)** | 55 | **3.35** | **13** | **37** | **0.5167** | **0.2891** | **1.0000** | 126.98 |
| **#2** | `RC_GLS` (`ConforGLS`) | 55 | 4.97 | 7 | 23 | 0.3505 | 0.2026 | 0.1099 | 274.67 |
| **#3** | `DMS_EC` (`SpecDual`) | 55 | 5.15 | 9 | 23 | 0.2933 | 0.2662 | 0.1080 | 138.12 |
| **#4** | `safe_hc` | 54 | 6.03 | 3 | 7 | 0.2016 | 0.2432 | 0.1099 | 19.17 |
| **#5** | `monti_cc` | 54 | 6.05 | 3 | 8 | 0.2144 | 0.2151 | 0.1099 | 37.36 |
| **#6** | `sc3_bulk` | 54 | 6.58 | 3 | 12 | 0.1556 | 0.0881 | 0.2696 | 87.29 |
| **#7** | `kmeans` | 55 | 6.61 | 2 | 9 | 0.1665 | 0.1690 | 0.1099 | 20.23 |
| **#8** | `spectral` | 55 | 6.63 | 6 | 11 | 0.2297 | 0.2307 | 0.0751 | 5.38 |
| **#9** | `agglomerative` | 55 | 6.69 | 3 | 9 | 0.1804 | 0.1983 | 0.1099 | 9.31 |
| **#10** | `gmm` | 55 | 6.92 | 3 | 9 | 0.1633 | 0.1336 | 0.1107 | 2.88 |
| **#11** | `cohirf_ref` | 55 | 8.27 | 2 | 4 | 0.0669 | 0.0890 | 0.0813 | 15.65 |
| **#12** | `hdbscan` | 55 | 10.48 | 0 | 1 | 0.0000 | 0.0000 | 0.0073 | 1.99 |

### 6.3 Scaling, Batch-Stress & Outlier Gates ([ablation_report.md](../results/ablation_report.md))
- **Large-$n$ Scaling:** `thyroid_ann` (`3,772`) runs in `0.27s–2.30s` (vs `45.98s–52.66s` dense); `synth_20k` (`20,000`) runs in `9.45s` (`1500.9 MB` peak RSS, `1.0000` ARI); `unsw_nb15` (`2,280,090`) runs in `5.00s`.
- **Batch-Stress Resilience:** `DMSC_GLS` (`AdaptiveSpec` core) achieves `0.5978` mean ARI (`0.7568` median) across 12 batch-shifted cohorts vs `0.1233` (`SpecDual`) and `0.1297` (`ConforGLS`), with `0.0000` clean median ARI drop (`0.3048` vs `0.3048`).
- **Outlier Detection (`EXP-02b`):** `1.0000` minimum AUROC across all tested outlier suites.

---

## 7. Trade-Offs & Practical Guidance

- **Use `AdaptiveSpec`** as the default unified solver across unknown regimes: it ranks #1 overall across both `55` dense/synthetic datasets (`3.35` mean rank) and the `11`-cohort small+large suite (`1.45` mean rank vs `ParesClust` `1.55`), while scaling cleanly to `2.28M` rows.
- **Use `SpecDual`** when fastest runtime on small $p \gg n$ expression arrays (`srbct_khan`, `mice_protein`) is desired without needing outlier tiers.
- **Use `ParesClust`** on severely imbalanced large-$N$ anomaly/intrusion clustering (`unsw_nb15` 9:1 split, `0.3852` vs `0.0916`) where rare minority classes should not be downweighted by conformal outlier trimming (`s_struct`).

---

## 8. Reproducibility

```bash
cd D:\DMSC_GLS
python data/download_cohorts.py        # Reconstructs local cohorts into data/cohorts/
python -m pytest tests/test_suite.py -v
python scripts/benchmark_suite.py --regime fixed_k
```
