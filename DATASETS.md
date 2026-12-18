# RMT-GLS Benchmark Dataset Inventory (60 Datasets)

All 60 datasets (47 real cohorts + 13 synthetic stress suites) used in Sections V and VI, verified against `data/manifest.json` and `data/loader.py`.

## 1. Real Cohorts (47 Datasets)

| # | Dataset | Source / Repository ID | N | p | K_true | Regime |
| ---: | :--- | :--- | ---: | ---: | ---: | :---: |
| 1 | `ap_breast_kidney` | openml_1158 | 604 | 10,935 | 2 | Regime A |
| 2 | `ap_breast_prostate` | openml_1122 | 413 | 10,935 | 2 | Regime A |
| 3 | `ap_colon_lung` | openml_1126 | 412 | 10,935 | 2 | Regime A |
| 4 | `ap_lung_kidney` | openml_1163 | 386 | 10,935 | 2 | Regime A |
| 5 | `ap_ovary_kidney` | openml_1149 | 458 | 10,935 | 2 | Regime A |
| 6 | `ap_ovary_lung` | openml_1140 | 324 | 10,935 | 2 | Regime A |
| 7 | `ap_prostate_lung` | openml_1155 | 195 | 10,935 | 2 | Regime A |
| 8 | `ap_prostate_ovary` | openml_1152 | 267 | 10,935 | 2 | Regime A |
| 9 | `arcene` | openml_1458 | 200 | 10,000 | 2 | Regime A |
| 10 | `arrhythmia` | sklearn / OpenML / UCI benchmark cohort (see `data/download_cohorts.py`) | 452 | 279 | 13 | Regime A |
| 11 | `bladderbatch` | Leek bladderbatch microarray corpus (ComBat benchmark) | 57 | 22,283 | 3 | Regime A |
| 12 | `breast_cancer_wdbc` | sklearn / OpenML / UCI benchmark cohort (see `data/download_cohorts.py`) | 569 | 30 | 2 | Regime A |
| 13 | `breast_chin` | Microarray gene-expression benchmark cohort (OpenML 45085--45101 / curated genomics corpus) | 118 | 22,215 | 2 | Regime A |
| 14 | `breast_vantveer` | openml_v2 | 97 | 24,188 | 2 | Regime A |
| 15 | `chemo_taxane` | openml_1085 | 159 | 61,359 | 2 | Regime A |
| 16 | `cifar10` | CIFAR-10 embedded via frozen DINOv2 ViT-S/14 (Oquab et al., TMLR 2024) | 60,000 | 384 | 10 | Regime B |
| 17 | `cns_pomeroy` | Microarray gene-expression benchmark cohort (OpenML 45085--45101 / curated genomics corpus) | 60 | 7,129 | 2 | Regime A |
| 18 | `colon_alon` | Microarray gene-expression benchmark cohort (OpenML 45085--45101 / curated genomics corpus) | 62 | 2,000 | 2 | Regime A |
| 19 | `covertype` | UCI Forest CoverType (Blackard & Dean, 1999; sklearn `fetch_covtype`) | 581,012 | 54 | 7 | Regime B |
| 20 | `dermatology` | sklearn / OpenML / UCI benchmark cohort (see `data/download_cohorts.py`) | 366 | 34 | 6 | Regime A |
| 21 | `digits_10c` | sklearn / OpenML / UCI benchmark cohort (see `data/download_cohorts.py`) | 1,797 | 64 | 10 | Regime B |
| 22 | `dlbcl_shipp` | Microarray gene-expression benchmark cohort (OpenML 45085--45101 / curated genomics corpus) | 77 | 5,469 | 2 | Regime A |
| 23 | `dry_bean` | UCI Dry Bean Dataset (Koklu & Ozkan, 2020; UCI ID 602) | 13,611 | 16 | 7 | Regime B |
| 24 | `ecoli` | openml_39 | 336 | 7 | 8 | Regime A |
| 25 | `gcm_ramaswamy` | Microarray gene-expression benchmark cohort (OpenML 45085--45101 / curated genomics corpus) | 190 | 16,063 | 14 | Regime A |
| 26 | `gli` | openml_45089 | 85 | 22,283 | 2 | Regime A |
| 27 | `har` | UCI Human Activity Recognition Using Smartphones (Anguita et al., ESANN 2013; UCI ID 240) | 10,299 | 561 | 6 | Regime B |
| 28 | `ionosphere` | sklearn / OpenML / UCI benchmark cohort (see `data/download_cohorts.py`) | 351 | 34 | 2 | Regime A |
| 29 | `leukemia_golub` | Microarray gene-expression benchmark cohort (OpenML 45085--45101 / curated genomics corpus) | 72 | 7,129 | 2 | Regime A |
| 30 | `lung_bhattacharjee` | Microarray gene-expression benchmark cohort (OpenML 45085--45101 / curated genomics corpus) | 203 | 12,600 | 5 | Regime A |
| 31 | `lung_gordon` | Microarray gene-expression benchmark cohort (OpenML 45085--45101 / curated genomics corpus) | 181 | 12,533 | 2 | Regime A |
| 32 | `lung_gse31210` | openml_1412 | 226 | 24 | 2 | Regime A |
| 33 | `lymphoma3_alizadeh` | Microarray gene-expression benchmark cohort (OpenML 45085--45101 / curated genomics corpus) | 66 | 4,026 | 3 | Regime A |
| 34 | `lymphoma9` | openml_v3 | 96 | 4,026 | 9 | Regime A |
| 35 | `mice_protein` | openml_v3 | 1,080 | 83 | 8 | Regime A |
| 36 | `mll_armstrong` | Microarray gene-expression benchmark cohort (OpenML 45085--45101 / curated genomics corpus) | 72 | 12,582 | 3 | Regime A |
| 37 | `mol_promoters` | openml_164 | 106 | 228 | 2 | Regime A |
| 38 | `ovarian` | openml_45098 | 253 | 15,154 | 2 | Regime A |
| 39 | `parkinsons` | openml_1488 | 195 | 22 | 2 | Regime A |
| 40 | `prostate_singh` | Microarray gene-expression benchmark cohort (OpenML 45085--45101 / curated genomics corpus) | 102 | 12,600 | 2 | Regime A |
| 41 | `qsar_biodeg` | openml_1494 | 1,055 | 41 | 2 | Regime A |
| 42 | `smk` | openml_45100 | 187 | 19,993 | 2 | Regime A |
| 43 | `srbct_khan` | Microarray gene-expression benchmark cohort (OpenML 45085--45101 / curated genomics corpus) | 83 | 2,308 | 4 | Regime A |
| 44 | `tcga_pancan_uci401` | Microarray gene-expression benchmark cohort (OpenML 45085--45101 / curated genomics corpus) | 801 | 20,531 | 5 | Regime A |
| 45 | `thyroid_ann` | sklearn / OpenML / UCI benchmark cohort (see `data/download_cohorts.py`) | 3,772 | 21 | 3 | Regime B |
| 46 | `unsw_nb15` | UNSW-NB15 Network Intrusion Dataset (Moustafa & Slay, MilCIS 2015) | 2,280,090 | 43 | 2 | Regime B |
| 47 | `wine` | sklearn / OpenML / UCI benchmark cohort (see `data/download_cohorts.py`) | 178 | 13 | 3 | Regime A |

## 2. Synthetic Stress Suites (13 Datasets)

| # | Dataset | Generator Module | N | p | K_true | Regime |
| ---: | :--- | :--- | ---: | ---: | ---: | :---: |
| 1 | `synth_sparse_highdim` | `data/synthetic/v1_synthetic.py` (`generate_synth_sparse_highdim`) | 180 | 500 | 4 | Regime A |
| 2 | `synth_batch_shift` | `data/synthetic/v1_synthetic.py` (`generate_synth_batch_shift`) | 240 | 300 | 3 | Regime A |
| 3 | `synth_hetero_reliability` | `data/synthetic/v1_synthetic.py` (`generate_synth_hetero_reliability`) | 210 | 200 | 3 | Regime A |
| 4 | `synth_highdim_tnoise` | `data/synthetic/v2_synthetic.py` (`generate_synth_highdim_tnoise`) | 200 | 600 | 4 | Regime A |
| 5 | `synth_imbalanced_omics` | `data/synthetic/v2_synthetic.py` (`generate_synth_imbalanced_omics`) | 205 | 400 | 4 | Regime A |
| 6 | `synth_nonlinear_manifold` | `data/synthetic/v2_synthetic.py` (`generate_synth_nonlinear_manifold`) | 210 | 250 | 3 | Regime A |
| 7 | `synth_multifactor_batch` | `data/synthetic/v2_batch_synthetic.py` (`generate_synth_multifactor_batch`) | 240 | 300 | 3 | Regime A |
| 8 | `synth_block_batch` | `data/synthetic/v2_batch_synthetic.py` (`generate_synth_block_batch`) | 240 | 300 | 3 | Regime A |
| 9 | `synth_nonlinear_batch` | `data/synthetic/v2_batch_synthetic.py` (`generate_synth_nonlinear_batch`) | 240 | 300 | 3 | Regime A |
| 10 | `synth_v3_sparse` | `data/synthetic/v3_synthetic.py` (`make_synth_v3_sparse`) | 220 | 1,200 | 4 | Regime A |
| 11 | `synth_v3_heavytail` | `data/synthetic/v3_synthetic.py` (`make_synth_v3_heavytail`) | 210 | 700 | 3 | Regime A |
| 12 | `synth_v3_imbalanced` | `data/synthetic/v3_synthetic.py` (`make_synth_v3_imbalanced`) | 240 | 500 | 5 | Regime A |
| 13 | `synth_v3_nonlinear` | `data/synthetic/v3_synthetic.py` (`make_synth_v3_nonlinear`) | 200 | 120 | 3 | Regime A |
