# Mathematical Formulation & Algorithms

This document specifies the exact mathematical formulations, equations, and algorithmic procedures implemented across the four constituent consensus clustering methods (**`DualLap-EC`**, **`MultiView-SVD`**, **`SR-ABGC`**, **`ConforGLS`**) and our proposed unified framework (**`RMT-GLS`**).

Let $X \in \mathbb{R}^{n \times p}$ denote the strictly unsupervised Stage-P2 standardized data matrix (`standardize_stage_p2` in [`src/common/preprocessing.py`](src/common/preprocessing.py)).

---

## 1. `DualLap-EC`
*Feature-Screened Multi-Metric Spectral & Error-Weighted Consensus* ([`src/methods/dual_lap_ec/`](src/methods/dual_lap_ec/__init__.py))

### 1.1 Analytical Winsorization & MAD-Contrast Feature Screening
Continuous columns ($>10$ unique values in standalone mode; $>5$ unique values across up to 40 leading rows in fast Regime A screening) are winsorized to $[q_{0.005}, q_{0.995}]$ when $n \ge 25$. For each feature $j \in \{1,\dots,p\}$:

$$
\mathrm{med}_j^{\mathrm{abs}} = \mathrm{med}\bigl(\lvert X_{:,j} - \mathrm{med}(X_{:,j}) \rvert\bigr), \qquad c_j = \frac{q_{0.90,j} - q_{0.10,j}}{\max\!\bigl(\mathrm{med}_j^{\mathrm{abs}},\, 0.15\,\sigma_j + 10^{-6}\bigr)}
$$

With log-compressed $z$-scores $z_{\mathrm{contrast}, j} = \mathrm{zscore}(\log(1 + \max(c_j, 0)))$ and $z_{\sigma, j} = \mathrm{zscore}(\log(1 + \sigma_j / \mathrm{med}(\sigma)))$, the soft relevance gate is:

$$
w_j = \mathrm{clip}\!\Bigl(\sigma\!\bigl(\gamma(0.75\,z_{\mathrm{contrast},j} + 0.25\,z_{\sigma,j})\bigr),\, 0.10,\, 1.0\Bigr), \quad \gamma = 0.8
$$

yielding the screened matrix $\tilde{X}_{:,j} = w_j X_{:,j}$.

### 1.2 Multi-Metric Dual-Scale Spectral Portfolio
Three base pairwise distance matrices $D^{(g)} \in \mathbb{R}^{n \times n}$ are constructed on $\tilde{X}$:
1. **Robust Euclidean**: $D^{(\mathrm{euc})}_{ij} = \|\tilde{x}_i - \tilde{x}_j\|_2$
2. **Pearson / Cosine**: $D^{(\mathrm{cos})}_{ij} = 1 - \frac{\langle \tilde{x}_i^c, \tilde{x}_j^c \rangle}{\|\tilde{x}_i^c\|_2 \|\tilde{x}_j^c\|_2}$ (row-centered if $p \ge 15$, uncentered otherwise)
3. **Spearman Rank**: rank-correlation distance (computed on top-1,500 features ranked by $w_j \sigma_j / \mathrm{med}(\sigma)$ when $p > 1{,}500$)

From each $D^{(g)}$, two graph operators are formed:
- **Diameter-Scaled Global RBF Normalized Laplacian**: $S_{ij}^{\mathrm{glap}} = \exp\!\bigl(-D_{ij} / \max(D)\bigr)$ ($10^{-8}$ connectivity floor), extracting eigenvector bands $d_{\mathrm{mid}}, d_{\mathrm{hi}}$ of $L_{\mathrm{sym}} = I - D_S^{-1/2} S^{\mathrm{glap}} D_S^{-1/2}$.
- **Self-Tuning Mutual-$k$NN Laplacian**: $S_{ij}^{\mathrm{knn}} = \exp\!\bigl(-D_{ij}^2 / (\sigma_i \sigma_j)\bigr)$ restricted to mutual $k$-nearest neighbors ($k_{\mathrm{loc}} \approx 0.06 n$, $k_{\mathrm{nb}} \approx 0.09 n$, $10^{-6}$ connectivity floor) at $k$ and $k+2$.

### 1.3 Error-Weighted Consensus & $K$-Selection
Let $A^{(m)} \in \{0,1\}^{n \times n}$ be the co-association matrix of view $m$ and $\bar{A} = \frac{1}{M}\sum_{m=1}^M A^{(m)}$. View weights combine consensus Frobenius error and silhouette quality $\mathrm{Sil}_m$:

$$
w_m = 0.70\,w^{\mathrm{soft}}_m + \frac{0.30}{M}
$$

When $K$ is unknown, standalone `DualLap-EC` selects $\hat{K}$ maximizing:

$$
Q(K) = 0.65\,\mathrm{Sil}_{\mathrm{geom}}(K) + 0.35\,\mathrm{Sil}_{\mathrm{cons}}(K)\bigl(1 - 0.5\,\mathrm{PAC}(H_w)\bigr)
$$

---

## 2. `MultiView-SVD`
*Multi-Scale Geometry Views & IRLS View-Weighted Bipartite SVD* ([`src/methods/multiview_svd/`](src/methods/multiview_svd/__init__.py))

### 2.1 Multi-Scale Geometry View Bank
On up to `fit_cap = 2000` samples, five complementary feature representations are constructed: Euclidean/$L_2$, Huberized 1D multimodal $R^2_{\mathrm{1D}}$, local $k$-NN Laplacian smoothness, Quantile-Normal transformation, and 32-D PCA.

### 2.2 IRLS Bipartite Anchor SVD & Inductive Assignment
Joint anchor prototypes ($m_{\mathrm{bip}} \le 180$) are formed via `MiniBatchKMeans` on concatenated $L_2$-normalized leading view slices, producing sparse $k$-NN RBF anchor matrices $Z^{(v)} \in \mathbb{R}^{n \times m_{\mathrm{bip}}}$ ($k_{\mathrm{eff}} \le 10$). Consensus graph $S = \sum_{v=1}^V w_v Z^{(v)}$ is solved via up to 12 Iteratively Reweighted Least Squares (IRLS) iterations:

$$
w_v^{(t+1)} \propto \frac{1}{2\sqrt{\|S^{(t)} - Z^{(v)}\|_F^2 + 10^{-8}}}, \qquad \sum_{v=1}^V w_v^{(t+1)} = 1
$$

Column-normalized SVD of $S D_c^{-1/2}$ extracts spectral coordinates in $O(n m_{\mathrm{bip}}^2)$, fused via LOO-ARI concordance spectral consensus, and generalized to $N > 2{,}000$ via $32{,}768$-chunked inductive nearest-centroid transfer in $O(N K p)$.

---

## 3. `SR-ABGC`
*Scalable Mixed-Gate + SR-$K$ + Core-Anchor Bipartite Diffusion Consensus* ([`src/methods/sr_abgc/`](src/methods/sr_abgc/__init__.py))

### 3.1 Mixed Continuous / Binary Feature Gates (`compute_mixed_feature_gates`)
For each feature $j \in \{1,\dots,p\}$:

$$
\mathrm{disp}_j = \begin{cases} 2\sqrt{p_{\mathrm{pos},j}(1 - p_{\mathrm{pos},j})}, & \text{if } \lvert \mathrm{unique}(X_{0:\min(n,200),j}) \rvert \le 3 \text{ (binary/ternary)} \\ 0.5\max(1.4826\,\mathrm{MAD}_j,\, 0.7413\,\mathrm{IQR}_j) + 0.5\,\sigma_{\mathrm{trim},j}, & \text{otherwise (continuous, trimmed } [q_{0.025}, q_{0.975}]\text{)} \end{cases}
$$

Binary and continuous dispersions are $z$-scored **separately** within their type mask and mapped to $g_j = \mathrm{clip}(0.65 + 0.35\,\sigma(\mathrm{clip}(z_j, -5, 5)),\, 0.65,\, 1.0)$, yielding gated features $X_g = X \odot g^\top$.

### 3.2 `SR-K` Stability-Calibrated $K$ Selection
Candidate $K \in [2, \min(10, \lfloor n_s / 25 \rfloor)]$ are scored on up to $2{,}500$ samples (32-D PCA if $d > 48$) using 20th-percentile/median Prediction Strength ($\mathrm{PS}_K$), $80\%$ bootstrap ARI ($\mathrm{BA}_K$), log-inertia reduction, normalized Silhouette, a $\log_2 K$ resolution term, and a $K=2$ collapse guard.

### 3.3 Core-Anchor Bipartite Label Diffusion in $O(N)$
1. **Landmarking**: Subsample $n_{\mathrm{fit}} = \min(N, 25{,}000)$ landmarks.
2. **Core-Prioritized Anchors**: Sample $m_{\mathrm{anch}} \le 240$ anchors from core points $\{i : r_i \ge 0.75\}$ in $\le 32$-D PCA geometry.
3. **Sparse CSR Bipartite Graph** $W \in \mathbb{R}^{n_{\mathrm{fit}} \times m_{\mathrm{anch}}}$ ($k_{\mathrm{eff}} \le 8$) modulated by $\sqrt{r_i \max(r^{\mathrm{anch}}_a, 0.1)}$.
4. **Anchored Diffusion** ($T = 2$ steps from view-aligned prior $P^{(0)} \in \mathbb{R}^{n_{\mathrm{fit}} \times K}$):

   $$
   P_{\mathrm{anch}}^{(t)} = D_c^{-1} W^\top \!\bigl(P^{(t)} \odot r^{1.5}\bigr), \qquad P^{(t+1)}_i = \mathrm{norm}_1\!\Bigl((1 - \alpha_i) P^{(0)}_i + \alpha_i \bigl(D_r^{-1} W P_{\mathrm{anch}}^{(t)}\bigr)_i\Bigr)
   $$

   with adaptive damping $\alpha_i = \mathrm{clip}\bigl(0.95(1 - r_i),\, 0.04,\, 0.88\bigr)$.

---

## 4. `ConforGLS`
*Gavish–Donoho RMT Shrinkage, Conformal Outlier Calibration, and Debiased GLS Consensus* ([`src/methods/confor_gls/`](src/methods/confor_gls/__init__.py))

### 4.1 Gavish–Donoho (2017) Optimal Frobenius Shrinkage & 4-Geometry Conformal Scoring
Centered $X_c$ is factored via thin/isometric/randomized SVD with aspect ratio $\beta = \min(n,p)/\max(n,p)$, median singular value $s_{\mathrm{med}}$, polynomial $\omega(\beta) = 0.56\beta^3 - 0.95\beta^2 + 1.82\beta + 1.43$, threshold $\tau_{\mathrm{GD}} = \omega(\beta)s_{\mathrm{med}}$, $\mathrm{scale} = \tau_{\mathrm{GD}}/(1 + \sqrt{\beta})$, and $y_k = s_k / \mathrm{scale}$:

$$
s_k^{\mathrm{shrunk}} = \begin{cases} \mathrm{scale}\cdot \dfrac{\sqrt{\max\bigl(0,\, (y_k^2 - \beta - 1)^2 - 4\beta\bigr)}}{y_k}, & y_k > 1 + \sqrt{\beta} + 10^{-6} \\ 0.25\,s_k, & \text{otherwise} \end{cases}
$$
Four standardized detectors feed composite anomaly score $a_i = 0.45\max_j g_{i,j}^+ + 0.35\sqrt{\frac{1}{4}\sum_j (g_{i,j}^+)^2} + 0.20\bar{g}_i$:
1. Cube-root Wilson–Hilferty $Q$-residual: $z_{Q,i} = \max\bigl(\tilde{z}_+(q_{\mathrm{rob}}^{1/3})_i,\, 0.7\,\tilde{z}_+(q_{\mathrm{raw}}^{1/3})_i\bigr)$
2. Multi-scale `ECOD`: $z_{\mathrm{ECOD},i} = 0.65\,\tilde{z}_+(e_X)_i + 0.35\,\tilde{z}_+(e_Z)_i$
3. Subspace `IsolationForest` ($120$ trees on $[Z_{\mathrm{sig},:,:16}, X_{:,\mathrm{top40}}]$)
4. Gated `LOF` + $k$-NN ratio on $Z_{\mathrm{sig}}$ ($0.75\times$ damped when $z_{Q,i} < 1.5$ and $z_{\mathrm{ECOD},i} < 1.5$)

MAD-fence calibration set $\mathcal{C} = \{j : a_j \le \mathrm{med}(a) + 2.5\,\mathrm{MAD}(a)\}$ (subject to a $\ge 0.78n$ floor) produces finite-sample conformal $p$-values $p_{\mathrm{conf},i}$ (with exponential upper-tail tie-breaking) and smooth structural weights $s_i^{\mathrm{struct}}$.

### 4.2 $K_m$-ary Debiased Ridge-GLS & $pc$-Normal Null Gate
Sample-view reliabilities $\rho_{m,i} = \mathrm{clip}(0.60\,q_{\mathrm{loc},m,i} + 0.40\,s_i^{\mathrm{struct}},\, 0.05,\, 0.94)$ yield channel gains $\kappa_{m,ij} = \rho_{m,i}\rho_{m,j}$, cluster collision baselines $b_m = \sum_c p_{m,c}^2$, and clipped debiased co-associations:

$$
T_{\mathrm{deb},m,ij} = \mathrm{clip}\!\left(\frac{A_{m,ij} - (1 - \kappa_{m,ij})b_m}{\max(\kappa_{m,ij},\, 10^{-4})},\; -0.25,\; 1.25\right)
$$

Over $P_{\mathrm{samp}} \le 6{,}000$ upper-triangular pairs, Ridge-ESS Correlated-GLS solves $\min_{w \in \Delta^{M-1}} w^\top \Sigma_{\mathrm{reg}} w + \lambda_{\mathrm{ess}} \|w\|_2^2$ via uniform gate ($\mathrm{cv}_{\mathrm{diag}} < 0.06$), closed-form KKT test ($A_{\mathrm{qp}}^{-1}\mathbf{1} > 0$), or `SLSQP` fallback, fusing consensus $H$ with $0.30$-power minority-class balancing and evaluating $pc$-normal null ratio $r_{\mathrm{null}}$ (`is_null_like` if $r_{\mathrm{null}} < 1.15$).

---

## 5. `RMT-GLS` (Proposed Unified Framework)
*Dual-Scale Regime Router at $N = 1{,}500$* ([`src/methods/rmt_gls/`](src/methods/rmt_gls/__init__.py))

### Regime A ($N \le 1{,}500$): Batch-Deconfounded Spectral + Conformal GLS
([`src/methods/rmt_gls/dmsc_gls.py`](src/methods/rmt_gls/dmsc_gls.py), [`src/methods/rmt_gls/dmsc_batch.py`](src/methods/rmt_gls/dmsc_batch.py), [`src/methods/rmt_gls/dmsc_fast.py`](src/methods/rmt_gls/dmsc_fast.py))
1. **Stage 0: Zero-Leakage MNN Batch Detection & Harmonization**: Tests candidate batch partitions via broad feature $R^2$, orthogonal-subspace cross-batch $k$-NN mixing, Gates A/B (silhouette & covariance alignment), and an anti-collapse silhouette-excess verification before within-batch residualization.
2. **Stage 1**: Gavish–Donoho (2017) shrinkage + 4-geometry conformal outlier trimming ($\mathrm{trim}_i = \mathrm{clip}(s_i^{\mathrm{struct}}, 0.05, 1.0)$).
3. **Stage 2**: Up to 14 diversity-pruned OOB-stabilized views (`ConforGLS`) + 6 inlier-screened non-Euclidean spectral Laplacians (`DualLap-EC`).
4. **Stage 3–4**: $K_m$-ary debiased Ridge-GLS consensus + mutual-$k$NN/MST extraction + $pc$-normal null gate + 4-tier assignment (`CORE`, `HALO`, `UNCERTAIN`, `OUTLIER`).

### Regime B ($N > 1{,}500$): $O(N)$ RMT SVD + IRLS + Core-Anchor Bipartite Path
([`src/methods/rmt_gls/pipeline.py`](src/methods/rmt_gls/pipeline.py))
1. **Mixed Gating & Landmarking**: Applies `SR-ABGC` mixed feature gates across all $N$ rows and samples $n_{\mathrm{fit}} = \min(N, 25{,}000)$ landmarks.
2. **Rank-32 RMT SVD & 3-Geometry Conformal Scoring**: Computes reconstruction $Q$-residuals, `ECOD`, and `IsolationForest` conformal $p_{\mathrm{conf},i}$ and $s_i^{\mathrm{struct}}$.
3. **Multi-View + IRLS Bipartite SVD**: Builds Euclidean/Cosine/GMM views plus 1 IRLS multi-view bipartite anchor SVD view (`MultiView-SVD`, $m_{\mathrm{bip}} \le 180$), using `SR-K` when $K$ is unknown.
4. **Reliability Diffusion & Inductive Assignment**: Blends $r_i = \mathrm{clip}(0.50\,s_i^{\mathrm{struct}} + 0.50\,\bar{a}_i,\, 0.30,\, 1.0)$, runs `SR-ABGC` core-anchor diffusion ($m_{\mathrm{anch}} \le 240, T = 2$), transfers via $O(N K p)$ nearest centroids for $N > 25{,}000$, and outputs sample tiers.
