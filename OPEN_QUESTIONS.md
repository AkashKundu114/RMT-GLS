# OPEN QUESTIONS & VERIFICATION ITEMS

All previously tracked `\todo{...}` placeholders in `paper_iccece2027/main.tex` and `% TODO-VERIFY` items in `paper_iccece2027/references.bib` have been resolved:

- **Hardware / software environment (`main.tex`):** Filled in exact benchmark environment (`Windows 11 (64-bit)`, `AMD Ryzen 9 8940HX (16 cores)`, `15.2 GB RAM`, `Python 3.14.6`, `numpy 2.4.6`, `scipy 1.18.0`, `scikit-learn 1.9.1`, single-threaded BLAS).
- **Ablation comparator (`main.tex`):** Retained `RMT-GLS (Regime A Core)` because all four ablated modules reside exclusively in Regime A.
- **High-D Omics estimated-$K$ gap (`main.tex`):** Explained root cause from `dmsc_fast.py` vs. `dual_lap_ec/pipeline.py` ($K_{\max} \le 26$ vs. $10$ and $0.08(K-2)/\sqrt{N} \le 0.011$).
- **Table V Large-$N$ est.-$K$ rows (`main.tex`):** Added verified `har` and `covertype` rows from `results/benchmark_all_60_unknown_k.csv`.
- **Hyperparameter / gate defaults (`main.tex`):** Clarified that $N_{\mathrm{thresh}}=1{,}500$ reflects $O(N^2)$ memory limits while Gates A/B, $0.08$, $0.65/0.35$, and $2.5\times$ are fixed analytical/conservative defaults rather than held-out grid-search parameters.
- **Citation verifications (`references.bib`):**
  - `jia2023ensemble`: Confirmed fourth author is `Wang, Yongheng` (`IEEE TNNLS 35(8):11168--11179, 2024`, DOI `10.1109/TNNLS.2023.3249207`).
  - `yang2019safe`: Confirmed *Bioinformatics* `35(8):1269--1277, 2019` (DOI `10.1093/bioinformatics/bty793`) matches the 4-learner heterogeneous SAFE-clustering reference ensemble (`_run_safe_hc`).
  - `meziani2025cohirf`: Verified acceptance/publication in *Transactions on Machine Learning Research (TMLR)* (arXiv:2502.00380).

*Note: Anonymous build removed per user request; author names, affiliations, emails, and GitHub link remain enabled in `paper_iccece2027/main.pdf` and `iccece2027_upload/paper.pdf`.*
