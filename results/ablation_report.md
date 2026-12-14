# `RMT-GLS` (Regime A Core) Full Ablation & Scaling Verification Report

> **Provenance note:** All numbers below match `results/ablation_benchmarks.csv` and `results/ablation_summary.csv` verbatim. In the CSV logs, `DMSC_GLS` denotes `RMT-GLS` (Regime A Core with `dmsc_anchor.py` above $N = 1{,}500$), `DMS_EC` / `RC_GLS` denote standalone `DualLap-EC*` / `ConforGLS*` comparators, and `DMSC_no_*` denote the four component ablations (`w/o Anchor Routing`, `w/o Batch Gate`, `w/o GLS Debias`, and `w/o DualLap Views`).

- Real cohorts evaluated: **42** (including all 23 core cohorts)
- Synthetic datasets evaluated: **13** + 8 three-batch shifted cohorts + 3 EXP-02b outlier suites + n=20,000 scaling suite
- Peak memory (n=20,000): **1216.2 MB** traced / **1500.9 MB** OS Peak RSS

## Quantitative Acceptance Gates

| Gate | Status | Observed |
| :--- | :---: | :--- |
| thyroid_ann fixed & unknown_k < 15s | PASS | 3.59s |
| synth_20k fixed & unknown_k < 15s | PASS | 10.13s |
| synth_20k peak RAM < 2.0 GB | PASS | traced=1216.2MB, RSS=1500.9MB |
| thyroid_ann ARI >= RC_GLS | PASS | DMSC=0.0018 vs RC=0.0008 |
| Batch stress mean ARI beats DMS_EC & RC_GLS | PASS | DMSC=0.5978 vs DMS=0.1233, RC=0.1297 |
| Clean cohort median ARI preserved (<= 0.01 drop vs no_batch) | PASS | DMSC=0.3048 vs no_batch=0.3048 |
| EXP-02b outlier AUROC >= 0.99 | PASS | min AUROC=1.00000 |

## Pareto Ablation Summary

| method            |   core23_median_ari_fixed |   all_cohorts_median_ari_fixed |   all_cohorts_median_ari_unk |   synth_clean_median_ari |   batch_stress_mean_ari |   batch_stress_median_ari |   exp02b_min_auroc |   n_le_1000_total_sec |   thyroid_ann_ari_fixed |   thyroid_ann_sec_fixed |   scale20k_sec_fixed |
|:------------------|--------------------------:|-------------------------------:|-----------------------------:|-------------------------:|------------------------:|--------------------------:|-------------------:|----------------------:|------------------------:|------------------------:|---------------------:|
| DMS_EC            |                    0.2933 |                         0.2662 |                       0.2693 |                   0.9857 |                  0.1233 |                    0.1325 |                nan |                 64.1  |                 -0.0257 |                   45.98 |               nan    |
| RC_GLS            |                    0.1776 |                         0.2026 |                       0.2132 |                   1      |                  0.1297 |                    0.1488 |                  1 |                164.02 |                  0.0008 |                   52.66 |               nan    |
| DMSC_GLS          |                    0.3048 |                         0.2891 |                       0.2596 |                   1      |                  0.5978 |                    0.7568 |                  1 |                 95.63 |                  0.0018 |                    2.3  |                 9.45 |
| DMSC_no_anchor    |                    0.3048 |                         0.2891 |                       0.2813 |                   1      |                  0.5983 |                    0.9214 |                nan |                 93.75 |                  0.0015 |                  115.51 |               nan    |
| DMSC_no_batch     |                    0.3048 |                         0.2891 |                       0.2596 |                   1      |                  0.1541 |                    0.1582 |                  1 |                 86.04 |                  0.0018 |                    1.83 |                 8.76 |
| DMSC_no_gls       |                    0.2739 |                         0.246  |                       0.2736 |                   1      |                  0.5996 |                    0.7692 |                  1 |                 92.87 |                  0.0018 |                    1.97 |                 7.33 |
| DMSC_no_dms_views |                    0.1776 |                         0.2141 |                       0.1406 |                   0.9305 |                  0.5457 |                    0.4678 |                  1 |                 79.84 |                  0.0014 |                    1.6  |                 6.02 |

## Batch Stress Suite Breakdown (fixed_k)

| dataset                   |   DMSC_GLS |   DMSC_no_batch |   DMS_EC |   RC_GLS |
|:--------------------------|-----------:|----------------:|---------:|---------:|
| breast_cancer_wdbc+3batch |     0.0253 |          0.0253 |   0.0253 |   0.0253 |
| dermatology+3batch        |     0.2186 |          0.2186 |   0.1709 |   0.2841 |
| digits_10c+3batch         |     0.5921 |          0.1907 |   0.1431 |   0.1753 |
| leukemia_golub+3batch     |     0.0968 |          0.1809 |   0.1809 |   0.1809 |
| lung_gordon+3batch        |     0.9214 |          0.0642 |   0.0642 |   0.0642 |
| mice_protein+3batch       |     0.239  |          0.2265 |   0.2689 |   0.2008 |
| synth_batch_shift         |     1      |          0.4394 |   0.1616 |   0.1616 |
| synth_block_batch         |     1      |          0.0011 |   0.0011 |   0.0011 |
| synth_multifactor_batch   |     1      |          0.0582 |   0.0545 |   0.0582 |
| synth_nonlinear_batch     |     1      |          0.2137 |   0.1911 |   0.1737 |
| tcga_pancan_uci401+3batch |     0.985  |          0.1354 |   0.1219 |   0.136  |
| wine+3batch               |     0.0957 |          0.0957 |   0.0957 |   0.0957 |

## Large-n Scaling Results

| dataset         |     n | regime    | method            |   k_est |   k_true |     ari |   runtime_sec | anchor_mode   |   peak_mem_mb |
|:----------------|------:|:----------|:------------------|--------:|---------:|--------:|--------------:|:--------------|--------------:|
| digits_10c      |  1797 | fixed_k   | DMS_EC            |      10 |       10 |  0.6885 |        10.77  | False         |         nan   |
| digits_10c      |  1797 | fixed_k   | RC_GLS            |      10 |       10 |  0.6544 |        14.253 | False         |         nan   |
| digits_10c      |  1797 | fixed_k   | DMSC_GLS          |      10 |       10 |  0.6945 |         1.591 | True          |         nan   |
| digits_10c      |  1797 | fixed_k   | DMSC_no_anchor    |      10 |       10 |  0.6802 |         9.463 | False         |         nan   |
| digits_10c      |  1797 | fixed_k   | DMSC_no_batch     |      10 |       10 |  0.6945 |         1.51  | True          |         nan   |
| digits_10c      |  1797 | fixed_k   | DMSC_no_gls       |      10 |       10 |  0.6914 |         1.598 | True          |         nan   |
| digits_10c      |  1797 | fixed_k   | DMSC_no_dms_views |      10 |       10 |  0.6051 |         1.289 | True          |         nan   |
| digits_10c      |  1797 | unknown_k | DMS_EC            |      10 |       10 |  0.683  |        26.732 | False         |         nan   |
| digits_10c      |  1797 | unknown_k | RC_GLS            |       8 |       10 |  0.6239 |        19.186 | False         |         nan   |
| digits_10c      |  1797 | unknown_k | DMSC_GLS          |       8 |       10 |  0.6476 |         2.753 | True          |         nan   |
| digits_10c      |  1797 | unknown_k | DMSC_no_anchor    |       8 |       10 |  0.7141 |        10.734 | False         |         nan   |
| digits_10c      |  1797 | unknown_k | DMSC_no_batch     |       8 |       10 |  0.6476 |         2.527 | True          |         nan   |
| digits_10c      |  1797 | unknown_k | DMSC_no_gls       |       8 |       10 |  0.6492 |         2.705 | True          |         nan   |
| digits_10c      |  1797 | unknown_k | DMSC_no_dms_views |       2 |       10 |  0.1392 |         2.502 | True          |         nan   |
| thyroid_ann     |  3772 | fixed_k   | DMS_EC            |       3 |        3 | -0.0257 |        45.982 | False         |         nan   |
| thyroid_ann     |  3772 | fixed_k   | RC_GLS            |       3 |        3 |  0.0008 |        52.655 | False         |         nan   |
| thyroid_ann     |  3772 | fixed_k   | DMSC_GLS          |       3 |        3 |  0.0018 |         2.303 | True          |         nan   |
| thyroid_ann     |  3772 | fixed_k   | DMSC_no_anchor    |       3 |        3 |  0.0015 |       115.508 | False         |         nan   |
| thyroid_ann     |  3772 | fixed_k   | DMSC_no_batch     |       3 |        3 |  0.0018 |         1.83  | True          |         nan   |
| thyroid_ann     |  3772 | fixed_k   | DMSC_no_gls       |       3 |        3 |  0.0018 |         1.974 | True          |         nan   |
| thyroid_ann     |  3772 | fixed_k   | DMSC_no_dms_views |       3 |        3 |  0.0014 |         1.596 | True          |         nan   |
| thyroid_ann     |  3772 | unknown_k | DMSC_GLS          |       4 |        3 |  0.0053 |         3.592 | True          |         nan   |
| thyroid_ann     |  3772 | unknown_k | DMSC_no_batch     |       4 |        3 |  0.0053 |         3.437 | True          |         nan   |
| thyroid_ann     |  3772 | unknown_k | DMSC_no_gls       |       5 |        3 |  0.0025 |         3.578 | True          |         nan   |
| thyroid_ann     |  3772 | unknown_k | DMSC_no_dms_views |       5 |        3 |  0.0037 |         3.136 | True          |         nan   |
| synth_scale_20k | 20000 | fixed_k   | DMSC_GLS          |       5 |        5 |  1      |         9.451 | True          |        1500.9 |
| synth_scale_20k | 20000 | fixed_k   | DMSC_no_batch     |       5 |        5 |  1      |         8.76  | True          |        1500.9 |
| synth_scale_20k | 20000 | fixed_k   | DMSC_no_gls       |       5 |        5 |  1      |         7.327 | True          |        1500.9 |
| synth_scale_20k | 20000 | fixed_k   | DMSC_no_dms_views |       5 |        5 |  1      |         6.019 | True          |        1500.9 |
| synth_scale_20k | 20000 | unknown_k | DMSC_GLS          |       5 |        5 |  1      |        10.133 | True          |        1500.9 |
| synth_scale_20k | 20000 | unknown_k | DMSC_no_batch     |       5 |        5 |  1      |         9.836 | True          |        1500.9 |
| synth_scale_20k | 20000 | unknown_k | DMSC_no_gls       |       5 |        5 |  1      |         9.972 | True          |        1500.9 |
| synth_scale_20k | 20000 | unknown_k | DMSC_no_dms_views |       5 |        5 |  1      |         8.613 | True          |        1500.9 |
