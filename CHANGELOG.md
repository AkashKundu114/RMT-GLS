# CHANGELOG — ICCECE 2027 Manuscript Editing (`iccece-submission`)

Branch: `iccece-submission` (created from untouched `main`; `src/` and `tests/` unmodified).

## Summary of Page Counts
- **Initial edits (Tasks 1–5 + Cut 1 Algorithms 1–4):** 9 pages (`main_anon.pdf`, 65 lines overflow; `main_camera.pdf`, 98 lines overflow)
- **After Cut 2 (removed Table I):** 9 pages (`main_anon` 67 lines; `main_camera` 94 lines)
- **After Cut 3a (removed Fig. 2):** 9 pages (`main_anon` 50 lines; `main_camera` 73 lines)
- **After Cut 3b (removed Table V):** 9 pages (`main_anon` 48 lines; `main_camera` 71 lines)
- **After Cut 4 (Table IV cleanup):** 9 pages (`main_anon` 48 lines; `main_camera` 71 lines)
- **After Cut 5 (minor Sec. III-B thresholds moved to `README.md`):** 9 pages (`main_anon` 20 lines; `main_camera` 48 lines)
- **After Cut 6 (figure size, table fonts, and inter-element spacing):** 9 pages (`main_anon` 14 lines; `main_camera` 32 lines)
- **After Cut 7 (merged Related Work paragraphs & dropped 10 least-relevant citations) + standalone `Code Availability` section:** **8 pages** (`main.pdf`: 560,764 bytes), 0 LaTeX errors, 0 BibTeX warnings, 0 `Overfull \hbox`, 38/38 citation keys matched.

---

## Task 1: Author Block & Code Availability (Single Non-Anonymous Build)
- Initially implemented an `\ifanon` blind-review toggle, then removed it per user direction (`also theres no need to create anon version, keep author name`).
- Single canonical build ([main.pdf](paper_iccece2027/main.pdf) and `iccece2027_upload/paper.pdf`) retains all 5 authors, Techno India University affiliations, emails, `pdfauthor` metadata, and the full GitHub URL (`https://github.com/AkashKundu114/RMT-GLS`) in `\section*{Code Availability}`.
- Removed stale `main_anon.*`, `main_camera.*`, `paper_anon.pdf`, and `paper_camera.pdf`.

---

## Task 2: Removal of Non-Existent Supplement References & Proof Sketches
- Deleted the Section IV sentence referencing `"the companion supplementary appendix submitted with this manuscript"`.
- Added inline definitions in Theorem 3 for $\pi_{m,ij}$ (inverse-variance view precision), $\tau_0$ (prior weight), and $S_{\mathrm{st},ij}$ (self-tuning $k$NN affinity prior).
- Added an inline definition in Sec. III-B Stage 4 for the pc-normal null ratio $r_{\mathrm{null}}$ (observed consensus silhouette divided by Gaussian-null silhouette, flagging unimodality when $r_{\mathrm{null}} < 1.15$, citing Şenbabaoğlu et al., 2014).
- Added concise 2–3 line `Proof Sketch` blocks directly beneath **Theorems 1, 2, 3, 5** and **Proposition 1**.
- Removed standalone Algorithms 1–4, retaining the unified **Algorithm 1** (formerly Algorithm 5) since Section III-A already specifies Methods 1–4 in prose.

---

## Task 3: Theorem Corrections & Term Definitions
- **Theorem 1:**
  - Paired part labels `(i)` and `(ii)`.
  - Explicitly stated the assumption that random labels on the complementary non-consensus event collide with rate $b_m$ independently of $T_{ij}$.
  - Explicitly clarified that the clipped estimator $\hat{T}_{m,ij}$ is strictly unbiased **only** when $\kappa_{m,ij} \ge \max\{b_m/(b_m+0.25), (1-b_m)/(1.25-b_m)\}$ (clipping inactive), and biased otherwise.
- **Theorem 4:** Explicitly qualified `"preventing false promotion to OUTLIER via the $a_i \ge 3.0$ route"`, noting that points can also be tiered `OUTLIER` via conformal permutation $p$-value $p^{\mathrm{conf}}_i \le 0.08$.
- Defined `$K_m$-ary` at first use ($K_m$ = number of clusters in view $m$).
- Defined `DIVI+` (`Dual-Metric Dispersion/Smoothness plus Loading`) in Method 4 based on `src/methods/confor_gls/spectral_core.py`.

---

## Task 4: Citations & `DATASETS.md`
- Replaced all raw BibTeX keys in Section V and Table IV (`[sc3_bulk]`, `[safe_hc]`, `[monti_cc]`, `[cohirf_ref]`, `[spectral]`, `[hdbscan]`, `[kmeans]`, `[gmm]`) with numbered `\cite{...}` citations.
- Verified and added literature entries in `paper_iccece2027/references.bib` (38 total entries, all cited in-text):
  - Monti et al. (Machine Learning 52, 2003), Strehl & Ghosh (JMLR 3, 2002), Kiselev et al. / SC3 (Nature Methods 14, 2017), Şenbabaoğlu et al. (Scientific Reports 4, 2014), Gavish & Donoho (IEEE Trans. Inf. Theory 60(8), 2014), Halko et al. (SIAM Review 53, 2011), Haghverdi et al. (Nature Biotechnology 36, 2018), Campello et al. / HDBSCAN (PAKDD 2013), Ng et al. (NIPS 2001), Zelnik-Manor & Perona (NIPS 2004), Liu et al. (ICDM 2008), Breunig et al. (SIGMOD 2000), Wilson & Hilferty (PNAS 17(12), 1931), Pedregosa et al. / scikit-learn (JMLR 12, 2011), Tibshirani & Walther (JCGS 14(3), 2005).
  - Dataset citations: Moustafa & Slay (UNSW-NB15, MilCIS 2015), Blackard & Dean (Covertype, 1999), Koklu & Ozkan (Dry Bean, 2020), Anguita et al. (HAR, ESANN 2013), Golub et al. (Science 286, 1999), Weinstein et al. / TCGA (Nature Genetics 45, 2013).
  - Flagged 3 unverified/preprint entries with `% TODO-VERIFY` (`jia2023ensemble`, `yang2019safe`, `meziani2025cohirf`).
- Rewrote Related Work to distinguish classical consensus works (Strehl & Ghosh 2002; Monti et al. 2003) from recent consensus clustering methods.
- Created `DATASETS.md` in the repository (47 real + 13 synthetic cohorts with $N$, $p$, $K_{\mathrm{true}}$, sources) and pointed readers in Section V to the repository dataset catalog (avoiding raw `.md`/`.csv` filenames in the manuscript prose).

---

## Task 5: Consistency Fixes & Missing Explanations
- **Abstract & Conclusion fairness:** Expanded `HALO`, `OUTLIER`, `SR-K`, `IRLS`, and $K_m$-ary; explicitly stated that `RMT-GLS` leads under known-$K$ whereas `DualLap-EC` leads on Common-55 estimated-$K$ accuracy while `RMT-GLS` leads on runtime (`3.05x` faster) and All-60.
- **Clean false trigger clarification:** Clarified `0/42` refers specifically to zero Stage-0 batch-gate triggers on Clean-42 (not zero outlier flags).
- **High-D Omics estimated-$K$ gap:** Added explanation that `RMT-GLS`'s lower High-D Omics estimated-$K$ mean (`0.306` vs. `0.419` MultiView-SVD / `0.389` DualLap-EC) stems from Regime A's spectral Prediction-Strength sweep over-splitting `19/29` cohorts to mean $\hat{K}=4.83$ vs. $K_{\mathrm{true}}=3.03$.
- **GLS Debias significance:** Added note that removing GLS Debias is non-significant on known-$K$ (`Holm p = 0.399`) while degrading estimated-$K$ (`-0.0309`).
- **26/55 vs. 2-cohort reconciliation:** Clarified the distinction between the legacy `DMSC_GLS` vs. unified `RMT-GLS` comparison (`0.5165` vs. `0.5195`) and the exact two-cohort delta (`digits_10c`, `thyroid_ann`).
- **$O(N)$ asymptotic caveat:** Noted that `covertype` and `unsw_nb15` runtimes are dominated by fixed landmark fitting (`n_fit`) overhead rather than asymptotic linear scanning.
- **Batch generation & outlier suite details:** Described the 4 synthetic batch shift generators and the 3-batch location-scale augmentation (`make_3batch_location_scale`) used on real cohorts; added exact sample sizes and contamination rates for the outlier AUROC suites (`N=240` at `6.25%`, `N=210` at `5.71%`, `N=1,999` at `5.00%`).
- **Runtime environment documented (`main.tex` line 330):** Filled in verified system/benchmark environment (`Windows 11 (64-bit)`, `AMD Ryzen 9 8940HX (16 cores)`, `15.2 GB RAM`, `Python 3.14.6`, `numpy 2.4.6`, `scipy 1.18.0`, `scikit-learn 1.9.1`, single-threaded BLAS) matching `paper_tmlr/main.tex`.
- **Ablation comparator decision (`main.tex` line 334):** Confirmed retaining `RMT-GLS (Regime A Core)` (`DMSC_GLS`) as the matched ablation comparator since all four ablated modules (Anchor Routing, Stage-0 Batch Gate, GLS Debias, DualLap Views) reside in Regime A.
- **High-D Omics estimated-$K$ root cause (`main.tex` line 341):** Inspected `dmsc_fast.py` vs. `dual_lap_ec/pipeline.py` and documented that over-splitting ($\hat{K}=4.83$ vs. $3.03$ true) stems from Regime A's higher $K_{\max} \le 26$ sweep ceiling (vs.\ $10$ in `DualLap-EC`) and weak parsimony term $0.08(K-2)/\sqrt{N} \le 0.011$ per step for $N \ge 57$.
- **Table V (`tab:large_n`) est.-$K$ completion (`main.tex` lines 441, 456–460):** Inserted verified `har` (`RMT-GLS` `0.330 / 4 / 3.8s`, `SR-ABGC` `0.298 / 5 / 2.5s`, `MultiView-SVD` `0.330 / 2 / 23.9s`) and `covertype` (`RMT-GLS` `0.042 / 3 / 4.6s`, `SR-ABGC` `0.004 / 2 / 1.9s`, `MultiView-SVD` `0.050 / 14 / 7.7s`) rows from `results/benchmark_all_60_unknown_k.csv`, tightened `fig_batch_heatmap` width (`0.42\textwidth`) and `tab:large_n` `\arraystretch` (`0.92`) to keep both builds at **8 pages**.
- **Final `\todo{...}` & `% TODO-VERIFY` cleanup:**
  - Clarified `N_thresh=1,500` ($O(N^2)$ memory limit) and fixed analytical/conservative defaults (`Gates A/B`, `0.08`, `0.65/0.35`, `2.5x`, not tuned via held-out validation splits) in `main.tex` line 197; removed `\todo` macro definition (`0` `\todo` placeholders remain).
  - Verified and updated all 3 BibTeX entries in `references.bib`: `jia2023ensemble` (`Wang, Yongheng`, IEEE TNNLS 2024), `yang2019safe` (Bioinformatics 35(8), DOI `10.1093/bioinformatics/bty793`), and `meziani2025cohirf` (*Transactions on Machine Learning Research*).
- **`Stage-0` / `Stage~0` terminology cleanup:** Replaced remaining `Stage-0` / `Stage~0` / `Stages~0--4` mentions in `main.tex` (and `stage0_r2` label) with descriptive `MNN batch gate` / `batch gate + Stages 1--4` labels.
- **Title update (`main.tex`, `metadata.txt`):** Removed `RMT-GLS:` prefix from `\title` and `pdftitle` (now *Regime-Adaptive Consensus Clustering via Random-Matrix Denoising, Conformal Calibration, and Bipartite Diffusion*), and synced `iccece2027_upload/metadata.txt` (updated title, current abstract, and all 5 authors).

---

## Page Budget Cuts Applied (Stopped at 8 Pages)
1. **Cut 1:** Removed Algorithms 1–4; kept unified Algorithm 1 only.
2. **Cut 2:** Removed **Table I** (4 failure modes moved into prose in Section I).
3. **Cut 3:** Removed **Fig. 2** (which duplicated Table III / known-$K$ summary) and **Table V** (per-family known-$K$ breakdown summarized inline).
4. **Cut 4:** Merged Table IV's `"w/o Anchor Routing"` ablation row into prose/caption and dropped the `Clean-42` column (and its redundant `Holm p = 0.0015` prose callout).
5. **Cut 5:** Moved minor Section III-B threshold constants into the repository documentation (`README.md`).
6. **Cut 6:** Reduced figure height/width, table font size (`\scriptsize`/`\footnotesize`), and inter-element spacing without altering template margins or base body fonts.
7. **Cut 7:** Merged Related Work paragraphs and removed 10 least-relevant citations (reducing the bibliography from 48 to 38 cited entries).
