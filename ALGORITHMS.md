# Mathematical Formulation & Algorithms

This document specifies the exact mathematical formulations, equations, and algorithmic procedures implemented in `D:\RMT-GLS` across the four contributor methods (**`DualLap-EC`**, **`ConforGLS`**, **`SR-ABGC`**, **`MultiView-SVD`**) and their unified synthesis (**`RMT-GLS`**).

Let $X \in \mathbb{R}^{n \times p}$ denote the Stage-P2 standardized data matrix (zero-leakage column-wise standardization).

---

## 1. `DualLap-EC` (Trinankur Guha)
*Feature-Screened Multi-Metric Spectral & Error-Weighted Dissimilarity Consensus* ([`src/methods/dual_lap_ec.py`](src/methods/dual_lap_ec.py))

### 1.1 Analytical Winsorization & MAD-Contrast Feature Screening
Continuous columns ($>10$ unique values) are winsorized to $[q_{0.01}, q_{0.99}]$. For each feature $j \in \{1,\dots,p\}$:
$$\mathrm{denom}_j = \max\!\bigl(\mathrm{MAD}_j,\, 0.15\,\sigma_j + 10^{-6}\bigr), \qquad c_j = \frac{q_{0.90,j} - q_{0.10,j}}{\mathrm{denom}_j}$$
With log-compressed $z$-scores $z_{\mathrm{contrast}, j} = \mathrm{zscore}(\log(1 + \max(c_j, 0)))$ and $z_{\sigma, j} = \mathrm{zscore}(\log(1 + \sigma_j / \mathrm{med}(\sigma)))$, the soft relevance gate is:
$$w_j = \mathrm{clip}\!\Bigl(\sigma\!\bigl(\gamma(0.75\,z_{\mathrm{contrast},j} + 0.25\,z_{\sigma,j})\bigr),\, w_{\min},\, 1.0\Bigr), \quad \gamma=0.8,\; w_{\min}=0.10$$
and the screened matrix is $\tilde{X}_{:,j} = w_j X_{:,j}$.

### 1.2 Multi-Metric Dual-Scale Spectral Portfolio
Three base pairwise distance matrices $D^{(g)} \in \mathbb{R}^{n \times n}$ are constructed on $\tilde{X}$ (and top-$k_{\mathrm{cap}}$ rank-weighted features):
1. **Robust Euclidean**: $D^{(\mathrm{euc})}_{ij} = \|\tilde{x}_i - \tilde{x}_j\|_2$
2. **Pearson / Cosine**: $D^{(\mathrm{cos})}_{ij} = 1 - \frac{\langle \tilde{x}_i^c, \tilde{x}_j^c \rangle}{\|\tilde{x}_i^c\|_2 \|\tilde{x}_j^c\|_2}$ (row-centered if $p \ge 15$, uncentered otherwise)
3. **Spearman Rank**: correlation distance on row-wise feature ranks ($p \ge 15$) or column-rank Euclidean ($p < 15$)

From each $D^{(g)}$, two graph operators are formed:
- **Global RBF Normalized Laplacian**: $S_{ij} = \exp\!\bigl(-d_{\mathrm{norm},ij}^2 / (2\tau^2)\bigr)$ where $d_{\mathrm{norm}} = D / \max(\mathrm{med}(D), 10^{-6})$, $\tau \in \{0.6, 1.0, 1.6\}$, $L_{\mathrm{sym}} = I - D_S^{-1/2} S D_S^{-1/2}$, taking eigenvector bands $d_{\mathrm{mid}}, d_{\mathrm{hi}}$ (dropping the trivial $\lambda_0$ vector).
- **Self-Tuning Mutual-$k$NN Laplacian**: $S_{ij} = \exp\!\bigl(-D_{ij}^2 / (\sigma_i \sigma_j)\bigr)$ restricted to mutual $k$-nearest neighbors ($k = \lfloor 0.06 n \rfloor$), with a $10^{-6}$ connectivity floor.

Base partitions $\{L^{(m)}\}_{m=1}^M$ are obtained via $K$-Means on $L_2$-normalized spectral embeddings and Ward clustering on similarity-PCA views.

### 1.3 Error-Weighted Consensus & Disagreement Penalization
Let $A^{(m)} \in \{0,1\}^{n \times n}$ be the binary co-association matrix of view $m$ and $\bar{A} = \frac{1}{M}\sum_{m=1}^M A^{(m)}$. View weights combine consensus Frobenius error and silhouette quality $\mathrm{Sil}_m$:
$$s_m = -\beta\,\frac{1}{n^2}\|A^{(m)} - \bar{A}\|_F^2 + 1.5\,\mathrm{Sil}_m, \qquad w^{\mathrm{soft}}_m = \frac{\exp(s_m - \max_r s_r)}{\sum_{r=1}^M \exp(s_r - \max_r s_r)}$$
$$w_m = 0.70\,w^{\mathrm{soft}}_m + \frac{0.30}{M}, \qquad \beta = 1.5$$
The weighted consensus and disagreement-penalized similarity are:
$$H_w = \sum_{m=1}^M w_m A^{(m)}, \qquad D_H = \sum_{m=1}^M w_m (1 - A^{(m)}), \qquad H_{\mathrm{net}} = \mathrm{clip}\!\bigl(H_w - \alpha\, D_H,\, 0,\, 1\bigr),\; \alpha = 0.30$$
Final clusters are extracted by hierarchical clustering on $1 - H_{\mathrm{net}}$, and $K$ (when unknown) maximizes:
$$Q(K) = 0.65\,\mathrm{Sil}_{\mathrm{geom}}(K) + 0.35\,\mathrm{Sil}_{\mathrm{cons}}(K)\bigl(1 - 0.5\,\mathrm{PAC}(H_w)\bigr)$$

---

## 2. `ConforGLS` (Akash Kundu)
*RMT-Shrunk Conformal Generalized Least-Squares Consensus* ([`src/methods/confor_gls/`](src/methods/confor_gls/__init__.py))

### 2.1 Gavish–Donoho RMT Denoising & $Q$-Residual
Let $X = U \Sigma V^\top$ be the SVD of $X \in \mathbb{R}^{n \times p}$ with aspect ratio $\beta = \min(n,p)/\max(n,p)$ and singular value median $\sigma_{\mathrm{med}}$. Using the Gavish–Donoho optimal hard threshold $\tau_{\mathrm{GD}} = \omega(\beta)\,\sigma_{\mathrm{med}}$:
$$\sigma_r^{\mathrm{shrunk}} = \max(\sigma_r - 0.5\,\tau_{\mathrm{GD}},\, 0) \quad \text{for signal modes } r \le r_{\mathrm{sig}}$$
yielding denoised signal coordinates $Z_{\mathrm{sig}} = U_{:,1:r_{\mathrm{sig}}} \Sigma^{\mathrm{shrunk}}_{1:r_{\mathrm{sig}}}$ and orthogonal $Q$-residual $q_i = \|x_i - \hat{x}_i^{\mathrm{sig}}\|_2^2$.

### 2.2 Multi-Geometry Anomaly Score & Adaptive-Fence Conformal $p$-Values
Four normalized detector scores are computed for each sample $i$:
1. Cube-root Wilson–Hilferty $Q$-residual: $z_{Q,i} = \max\bigl(z_+(\sqrt[3]{q_{\mathrm{rob},i}}),\, 0.7\,z_+(\sqrt[3]{q_{\mathrm{raw},i}})\bigr)$
2. Multi-scale ECOD on $X$ and $Z_{\mathrm{sig}}$: $z_{\mathrm{ECOD},i} = 0.65\,z_+(e_{X,i}) + 0.35\,z_+(e_{Z,i})$
3. Subspace Isolation Forest on $[Z_{\mathrm{sig}}, X_{\mathrm{top}}]$: $z_{\mathrm{IF},i}$
4. Local density ratio (LOF + $k$-NN on $Z_{\mathrm{sig}}$), damped by $0.75$ when $z_{Q,i} < 1.5$ and $z_{\mathrm{ECOD},i} < 1.5$ to protect boundary halos.

Stacking $g_i = [z_{Q,i}, z_{\mathrm{ECOD},i}, z_{\mathrm{IF},i}, z_{\mathrm{loc},i}^{\mathrm{gated}}]^\top$ and $g_i^+ = \max(g_i, 0)$:
$$a_i = 0.45\,\max_j g_{i,j}^+ + 0.35\,\sqrt{\frac{1}{4}\sum_{j=1}^4 (g_{i,j}^+)^2} + 0.20\,\bar{g}_i$$
Calibration set $\mathcal{C} = \{a_j : a_j \le \mathrm{med}(a) + 2.5\,\mathrm{MAD}(a)\}$ yields finite-sample conformal $p$-values and structural inlier weights:
$$p^{\mathrm{conf}}_i = \frac{1 + |\{j \in \mathcal{C} : a_j \ge a_i\}|}{|\mathcal{C}| + 1}, \qquad s^{\mathrm{struct}}_i = \mathrm{clip}\!\left(\frac{1}{1 + \exp(0.8(a_i - 2.2))},\, 0.05,\, 1.0\right)$$

### 2.3 Debiased Correlated-GLS Consensus & $pc$-Normal Null Gating
For $M$ diverse OOB-stabilized views with co-association matrices $A^{(m)}$, define the debiased residual matrix $E_{m,\cdot}$ and shrinkage-regularized covariance $\hat{\Sigma}_E = (1 - \lambda)\mathrm{Cov}(E) + \lambda\,\mathrm{diag}(\mathrm{Cov}(E))$. The GLS view weights solve:
$$w_{\mathrm{GLS}} = \frac{\hat{\Sigma}_E^{-1}\mathbf{1}}{\mathbf{1}^\top \hat{\Sigma}_E^{-1}\mathbf{1}} \quad \text{(projected onto the simplex)}$$
forming $H = \sum_{m=1}^M w_{\mathrm{GLS}, m} A^{(m)}$. Unimodal null gating tests the leading non-trivial spectral gap ratio $r_{\mathrm{null}}$ against a $pc$-normal baseline; $r_{\mathrm{null}} < 1.15$ flags `is_null_like = True`.

---

## 3. `SR-ABGC` (Anubhab Naskar)
*Scalable Mixed-Gate + SR-$K$ + Core-Anchor Bipartite Diffusion Consensus* ([`src/methods/sr_abgc/`](src/methods/sr_abgc/__init__.py))

### 3.1 Mixed Continuous / Binary Feature Gates
For each feature $j \in \{1,\dots,d\}$:
$$\mathrm{disp}_j = \begin{cases} 2\sqrt{p_j(1 - p_j)}, & \text{if } |\mathrm{unique}(X_{:,j})| \le 3 \text{ (Bernoulli)} \\ 0.5\max(1.4826\,\mathrm{MAD}_j,\, 0.7413\,\mathrm{IQR}_j) + 0.5\,\sigma_{\mathrm{trim},j}, & \text{otherwise (Continuous)} \end{cases}$$
Binary and continuous dispersions are $z$-scored **separately** within their type mask and mapped to $g_j = 0.65 + 0.35\,\sigma(z_j)$, yielding gated features $X_g = X \odot g^\top$.

### 3.2 SR-$K$ Stability-Calibrated $K$ Selection
Candidate $K \in \{2,\dots,K_{\max}\}$ are scored by combining multi-view ARI agreement across subsample/projection views with normalized Silhouette and penalized over-splitting, selecting $K^*$ with maximum stability-adjusted score.

### 3.3 Core-Anchor Bipartite Label-Diffusion Consensus in $O(N \cdot m)$
1. **Landmarking**: If $N > 25{,}000$, fit on $25{,}000$ landmarks and assign out-of-sample.
2. **Core-Prioritized Anchors**: Restrict anchor K-Means to reliable core points $\{i : r_i \ge 0.75\}$ (in $\le 32$-D PCA geometry) to obtain $m$ anchors $\{c_a\}_{a=1}^m$ with reliabilities $r^{\mathrm{anch}}_a$.
3. **Reliability-Modulated Sparse Bipartite Graph** $W \in \mathbb{R}^{N \times m}$ (top-$k$ nearest anchors per sample):
   $$W_{ia} = \frac{\exp(-\|x_i - c_a\|_2^2 / (2\sigma_i^2))}{\sum_{b \in \mathcal{N}_k(i)} \exp(-\|x_i - c_b\|_2^2 / (2\sigma_i^2))} \cdot \sqrt{r_i\, r^{\mathrm{anch}}_a}$$
4. **Core-Weighted Bipartite Diffusion** ($T$ steps from view-aligned prior $P^{(0)} \in \mathbb{R}^{N \times K}$):
   $$P_{\mathrm{anch}}^{(t)} = D_c^{-1} W^\top \!\bigl(P^{(t)} \odot r^{1.5}\bigr), \qquad P^{(t+1)}_i = (1 - \alpha_i) P^{(0)}_i + \alpha_i \bigl(D_r^{-1} W P_{\mathrm{anch}}^{(t)}\bigr)_i$$
   with adaptive damping $\alpha_i = \mathrm{clip}\bigl(0.95(1 - r_i),\, 0.04,\, 0.88\bigr)$, diffusing labels from high-reliability cores to uncertain boundary samples without drifting core prototypes.

---

## 4. `MultiView-SVD` (Rupankar Ghatak)
*Multi-Scale Geometry Views & IRLS View-Weighted Bipartite SVD* ([`src/methods/multiview_svd.py`](src/methods/multiview_svd.py))

### 4.1 Multi-Scale Geometry View Bank
On up to `fit_cap = 2000` samples, four complementary feature representations are constructed:
- $V_1$: $L_2$-normalized or standardized features with Laplacian-score / variance screening
- $V_2^{\mathrm{r2}}, V_2^{\mathrm{lap}}$: robust rank-2 and Laplacian-screened subspaces
- $V_3^q$: Quantile-Normal transformed features (capped at $\le 600$ columns)
- $V_4^{\mathrm{pca}}$: leading $L_2$-normalized PCA components

### 4.2 IRLS Bipartite Anchor SVD
Joint anchor prototypes ($m \le 180$) are formed via MiniBatchKMeans on concatenated leading view slices, producing sparse $k$-NN RBF anchor graphs $Z^{(v)} \in \mathbb{R}^{n \times m}$ for each view $v \in \{1,\dots,V\}$. Consensus graph $S = \sum_{v=1}^V w_v Z^{(v)}$ is solved via Iteratively Reweighted Least Squares (IRLS):
$$w_v^{(t+1)} \propto \frac{1}{2\sqrt{\|S^{(t)} - Z^{(v)}\|_F^2 + 10^{-8}}}, \qquad \sum_{v=1}^V w_v^{(t+1)} = 1$$
Normalized bipartite SVD on $\tilde{S} = D_r^{-1/2} S D_c^{-1/2} = U \Sigma V^\top$ yields spectral embedding $U_{:,1:K+2}$ and bipartite Laplacian eigenvalues $\lambda_r = 1 - \sigma_r^2$.

### 4.3 Inductive Out-of-Sample Prediction
For $N > 2000$, cluster centroids $\{ \mu_k \}_{k=1}^K$ computed on `fit_cap` samples are used to assign all $N$ samples in $O(N \cdot K \cdot p)$ via nearest centroid (Euclidean or cosine).

---

## 5. `RMT-GLS` (Akash Kundu — Unified Synthesis)
*Random-Matrix-Whitened Dual-Scale Conformal GLS & Anchor-Bipartite Consensus* ([`src/methods/rmt_gls.py`](src/methods/rmt_gls.py))

`RMT-GLS` routes inputs dynamically by sample regime $N$ to achieve Pareto optimality across small-$N$ high-$p$ omics and million-scale tabular/vision/cyber cohorts:

### Regime A: Dense RMT-Spectral + Conformal GLS + Batch Deconfounding ($N \le 1{,}500$)
([`src/methods/dmsc_gls.py`](src/methods/dmsc_gls.py), [`src/methods/dmsc_batch.py`](src/methods/dmsc_batch.py), [`src/methods/dmsc_fast.py`](src/methods/dmsc_fast.py))
1. **Conformal Outlier & Dual-Space Trimming**: Compute $s^{\mathrm{struct}}_i$ and $p^{\mathrm{conf}}_i$ from $Q$-residual, ECOD, Isolation Forest, and LOF/$k$-NN.
2. **Unsupervised Batch Detection & MNN Deconfounding**: Detect latent batch shifts via mutual-nearest-neighbor (MNN) mixing and covariance alignment in the orthogonal subspace, with anti-collapse verification before harmonization.
3. **Unified Multi-Metric + RMT-Whitened Views**: Combine winsorized MAD + mixed binary dispersion gates, Cosine/Spearman RBF + mutual-$k$NN Laplacians (`DualLap-EC`), and RMT-whitened OOB views (`ConforGLS`).
4. **Minority-Balanced Correlated-GLS Consensus**: Solve Correlated-GLS weights $w_{\mathrm{GLS}}$ with $0.30$-power minority-class balancing ($H = \sum_m w_m A^{(m)}$) and $pc$-normal unimodal null gating.

### Regime B: $O(N)$ RMT SVD + IRLS Multi-View + Conformal Core-Anchor Diffusion ($N > 1{,}500$)
([`src/methods/rmt_gls.py`](src/methods/rmt_gls.py))
1. **Landmarking**: Subsample $n_{\mathrm{fit}} = \min(N, 25{,}000)$ landmarks and apply `SR-ABGC` mixed feature gates.
2. **Marchenko–Pastur RMT SVD & Conformal Scoring**: Extract signal subspace $Z_{\mathrm{fit}}$ above the MP edge $\lambda_+ = \sigma_{\mathrm{MP}}^2 (1 + \sqrt{p/n_{\mathrm{fit}}})^2$ and compute conformal anomaly scores $a_i$, $p^{\mathrm{conf}}_i$, and $s^{\mathrm{struct}}_i$ ($Q$-residual + ECOD + Isolation Forest).
3. **Multi-View + IRLS Bipartite SVD Portfolio**: Build Euclidean, Cosine, GMM ($n_{\mathrm{fit}} \le 6000$), and IRLS bipartite anchor SVD (`MultiView-SVD` over $[Z_{\mathrm{fit}}, Z_{\mathrm{cos}}, V_3^q]$) partitions.
4. **Conformal Core-Anchor Diffusion**: Weight sample reliabilities by $r_i = 0.60\, s^{\mathrm{struct}}_i + 0.40\, \bar{a}_{\mathrm{view},i}$, select $K^*$ via `SR-K` (if `unknown_k`), and run `SR-ABGC` core-anchor bipartite diffusion to assign all $N$ samples in $O(N)$.
