"""DualLap-EC: Feature-Screened Multi-Metric Spectral & Error-Weighted Dissimilarity Consensus.

Design overview:
  1. Analytical, label-free MAD-contrast + dispersion screening with extreme continuous
     winsorization (replacing noisy wrapper optimization on low-signal omics).
  2. Dual-scale spectral portfolio:
       - Global RBF Normalized Laplacians across Robust-Euclidean, Pearson/Cosine,
         and Spearman Rank distances evaluated at d_mid..d_hi eigenvector bands
         (recovering sparse subspace & heavy-tail regimes where noise dominates top-k).
       - Self-Tuning Mutual-kNN Laplacians (Zelnik-Manor on Robust-Euclidean & Cosine)
         evaluated at exact k..k+2 bands (preserving manifold topology & norm invariance).
       - Screened Similarity-PCA Ward views for linear/convex precision.
  3. Floored intrinsic-embedding error-weighted consensus (w_m with 0.30/M floor + D_H)
     + consensus linkage extraction (preserving unbalanced minority subtypes).
  4. Single-pass cached spectral bank for PAC + fixed-geometry Silhouette est-K selection.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.stats import rankdata
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import silhouette_score

from ...common.base import ClusteringMethod
from ...common.matrix_utils import coassociation_matrix, sanitize_input


def _winsorize_continuous(X: np.ndarray, q_lo: float = 0.005, q_hi: float = 0.995) -> np.ndarray:
    """Winsorize continuous columns at extreme sample quantiles to limit single-sample spikes."""
    n, p = X.shape
    if n < 25:
        # Small-sample extreme quantiles are too noisy to clip reliably.
        return X.copy()
    Xw = X.copy()
    lo = np.quantile(Xw, q_lo, axis=0)
    hi = np.quantile(Xw, q_hi, axis=0)
    span_ok = (hi - lo) > 1e-12
    for j in range(p):
        if span_ok[j]:
            col = Xw[:, j]
            # Skip discrete/categorical columns so integer codes are not distorted.
            if len(np.unique(col[: min(n, 40)])) > 5:
                Xw[:, j] = np.clip(col, lo[j], hi[j])
    return Xw


def compute_dual_feature_weights(
    X: np.ndarray,
    screen_gamma: float = 0.8,
    min_weight: float = 0.10,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute label-free feature relevance weights in [min_weight, 1.0] and active ranking."""
    n, p = X.shape
    if p <= 1:
        return np.ones(p, dtype=np.float64), np.ones(p, dtype=np.float64)

    med = np.median(X, axis=0)
    mad = np.median(np.abs(X - med), axis=0)
    sd = np.std(X, axis=0)
    # Guard against zero MAD on sparse/skewed features while preserving outlier resistance.
    denom = np.maximum(mad, 0.15 * sd + 1e-6)
    q90 = np.percentile(X, 90.0, axis=0)
    q10 = np.percentile(X, 10.0, axis=0)
    contrast = (q90 - q10) / denom

    # Log-compress heavy-tailed contrast/dispersion ratios before z-scoring into a soft gate.
    c_log = np.log1p(np.maximum(contrast, 0.0))
    c_med = float(np.median(c_log))
    c_sd = float(np.std(c_log)) + 1e-6
    z_contrast = (c_log - c_med) / c_sd

    sd_rel = sd / (float(np.median(sd)) + 1e-6)
    sd_log = np.log1p(np.maximum(sd_rel, 0.0))
    z_sd = (sd_log - float(np.median(sd_log))) / (float(np.std(sd_log)) + 1e-6)

    score = screen_gamma * (0.75 * z_contrast + 0.25 * z_sd)
    gates = 1.0 / (1.0 + np.exp(-np.clip(score, -6.0, 6.0)))
    weights = np.clip(gates, min_weight, 1.0).astype(np.float64)
    rank_score = weights * np.maximum(sd_rel, 1e-6)
    return weights, rank_score


def _pearson_cosine_distance(X: np.ndarray) -> np.ndarray:
    """Sample correlation (p >= 15) or cosine distance matrix in [0, 2]."""
    n, p = X.shape
    # Center rows for Pearson correlation when enough features exist; keep uncentered cosine in low-D.
    Xc = (X - X.mean(axis=1, keepdims=True)) if p >= 15 else X
    norms = np.linalg.norm(Xc, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    Xn = Xc / norms
    sim = np.clip(Xn @ Xn.T, -1.0, 1.0)
    D = np.clip(1.0 - sim, 0.0, 2.0)
    np.fill_diagonal(D, 0.0)
    return 0.5 * (D + D.T)


def _spearman_distance(X: np.ndarray) -> np.ndarray:
    """Rank-correlation distance across features (p >= 15) or feature-rank Euclidean (p < 15)."""
    n, p = X.shape
    if p >= 15:
        Xr = np.vstack([rankdata(row) for row in X])
        Xrc = Xr - Xr.mean(axis=1, keepdims=True)
        norms = np.linalg.norm(Xrc, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        Xrn = Xrc / norms
        sim = np.clip(Xrn @ Xrn.T, -1.0, 1.0)
        D = np.clip(1.0 - sim, 0.0, 2.0)
    else:
        # Too few features for row-wise rank correlation; use normalized column ranks instead.
        X_colrank = np.column_stack([rankdata(X[:, j]) / max(1.0, float(n)) for j in range(p)])
        D = squareform(pdist(X_colrank, metric="euclidean")) if n > 1 else np.zeros((n, n))
    np.fill_diagonal(D, 0.0)
    return 0.5 * (D + D.T)


def _euclidean_distance(X: np.ndarray) -> np.ndarray:
    """Symmetric pairwise Euclidean distance matrix with zero diagonal."""
    n = X.shape[0]
    D = squareform(pdist(X, metric="euclidean")) if n > 1 else np.zeros((n, n))
    np.fill_diagonal(D, 0.0)
    return 0.5 * (D + D.T)


def _norm_laplacian_from_dist(D: np.ndarray) -> np.ndarray:
    """Global RBF normalized Laplacian eigenvectors (SC3-style non-trivial eigenbasis)."""
    n = D.shape[0]
    if n <= 2:
        return np.eye(n, dtype=np.float64)
    scale = float(np.max(D))
    if scale <= 1e-12:
        return np.eye(n, dtype=np.float64)
    # Normalize by dataset diameter for scale invariance across metrics and feature counts.
    A = np.exp(-D / (scale + 1e-12))
    A = np.maximum(0.5 * (A + A.T), 1e-8)
    np.fill_diagonal(A, 0.0)
    deg = np.sum(A, axis=1)
    d_is = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    L_sym = np.eye(n) - (d_is[:, None] * A) * d_is[None, :]
    L_sym = 0.5 * (L_sym + L_sym.T)
    vals, vecs = np.linalg.eigh(L_sym)
    order = np.argsort(vals)
    start = 1 if n > 2 else 0  # Drop trivial constant eigenvector.
    return vecs[:, order[start:]]


def _sim_pca_coords(D: np.ndarray, max_dims: int) -> np.ndarray:
    """Deterministic doubly-centered Gram/PCA embedding of a dissimilarity matrix."""
    n = D.shape[0]
    G = -0.5 * (D ** 2)
    B = G - G.mean(axis=1, keepdims=True) - G.mean(axis=0, keepdims=True) + float(G.mean())
    B = 0.5 * (B + B.T)
    vals, vecs = np.linalg.eigh(B)
    order = np.argsort(vals)[::-1]
    use_d = min(max_dims, n)
    vals_pos = np.maximum(vals[order[:use_d]], 0.0)
    return vecs[:, order[:use_d]] * np.sqrt(vals_pos)[None, :]


def _self_tuning_knn_laplacian(D_dist: np.ndarray, knn_k_frac: float = 0.06) -> tuple[np.ndarray, np.ndarray]:
    """Zelnik-Manor self-tuning mutual-kNN affinity & Ng-Jordan-Weiss Laplacian eigenvectors."""
    n = D_dist.shape[0]
    if n <= 3:
        return np.eye(n, dtype=np.float64), np.eye(n, dtype=np.float64)
    k_loc = int(np.clip(round(knn_k_frac * n), 3, min(10, n - 1)))
    sorted_d = np.sort(D_dist, axis=1)
    sigma = np.maximum(sorted_d[:, min(k_loc, n - 1)], 1e-6)
    denom = sigma[:, None] * sigma[None, :]
    A = np.exp(-(D_dist ** 2) / (denom + 1e-12))

    k_nb = int(np.clip(round(knn_k_frac * n * 1.5), 4, min(12, n - 1)))
    nn_idx = np.argsort(D_dist, axis=1)[:, 1 : k_nb + 1]
    mask = np.zeros((n, n), dtype=np.float64)
    rows = np.arange(n)[:, None]
    mask[rows, nn_idx] = 1.0
    mask = np.maximum(mask, mask.T)
    # Small 1e-6 floor keeps the affinity graph connected for stable eigendecomposition.
    A = A * mask + 1e-6
    A = 0.5 * (A + A.T)
    np.fill_diagonal(A, 0.0)

    deg = np.sum(A, axis=1)
    d_is = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    L_sym = np.eye(n) - (d_is[:, None] * A) * d_is[None, :]
    L_sym = 0.5 * (L_sym + L_sym.T)
    vals, vecs = np.linalg.eigh(L_sym)
    order = np.argsort(vals)
    return vecs[:, order], vals[order]


class DualLapEC(ClusteringMethod):
    """Feature-Screened Multi-Metric Spectral & Error-Weighted Dissimilarity Consensus.

    Supports ablation modes:
      - ``variant='full'`` (canonical ``specdual_ec``)
      - ``variant='noscreen'`` (disables MAD+tail feature screening, sets w_j=1)
      - ``variant='uniform'`` (disables w_m + D_H error weighting, uses uniform consensus)
      - ``variant='euconly'`` (uses only robust winsorized Euclidean views)
    """

    name = "specdual_ec"

    def __init__(
        self,
        screen_gamma: float = 0.8,
        alpha_dissim: float = 0.30,
        beta_weight: float = 1.5,
        knn_k_frac: float = 0.06,
        top_spear_cap: int = 1500,
        consensus_linkage: str = "average",
        variant: str = "full",
        **kwargs: Any,
    ) -> None:
        super().__init__(
            screen_gamma=screen_gamma,
            alpha_dissim=alpha_dissim,
            beta_weight=beta_weight,
            knn_k_frac=knn_k_frac,
            top_spear_cap=top_spear_cap,
            consensus_linkage=consensus_linkage,
            variant=variant,
            **kwargs,
        )
        self.screen_gamma = float(screen_gamma)
        self.alpha_dissim = float(alpha_dissim)
        self.beta_weight = float(beta_weight)
        self.knn_k_frac = float(knn_k_frac)
        self.top_spear_cap = int(top_spear_cap)
        self.consensus_linkage = str(consensus_linkage)
        self.variant = str(variant)
        if self.variant != "full":
            self.name = f"specdual_{self.variant}"

    def _build_spectral_bank(self, X_clean: np.ndarray, k_hint_max: int) -> dict[str, np.ndarray]:
        """Compute multi-scale spectral and PCA subspaces once per dataset."""
        n, p = X_clean.shape
        X_win = _winsorize_continuous(X_clean)

        if self.variant == "noscreen":
            weights = np.ones(p, dtype=np.float64)
            rank_score = np.std(X_win, axis=0)
        else:
            weights, rank_score = compute_dual_feature_weights(X_win, screen_gamma=self.screen_gamma)

        self._feature_weights_ = weights
        X_w = X_win * weights[None, :]
        max_dims = min(max(16, k_hint_max + 8, int(round(0.08 * n)) + 2), max(2, n - 1))

        D_rob = _euclidean_distance(X_w)
        knn_rob, _ = _self_tuning_knn_laplacian(D_rob, knn_k_frac=self.knn_k_frac)

        bank: dict[str, np.ndarray] = {
            "glap_rob": _norm_laplacian_from_dist(D_rob)[:, :max_dims],
            "knn_rob": knn_rob[:, :max_dims],
            "pca_rob": _sim_pca_coords(D_rob, max_dims=max_dims),
        }

        if self.variant != "euconly":
            D_cos = _pearson_cosine_distance(X_w)
            if p > self.top_spear_cap:
                # Cap Spearman rank computation to top-ranked features to bound high-D runtime.
                top_idx = np.sort(np.argsort(rank_score)[::-1][: self.top_spear_cap])
                X_top = X_win[:, top_idx] * weights[top_idx][None, :]
            else:
                X_top = X_w
            D_spear = _spearman_distance(X_top)
            knn_cos, _ = _self_tuning_knn_laplacian(D_cos, knn_k_frac=self.knn_k_frac)

            bank.update({
                "glap_cos": _norm_laplacian_from_dist(D_cos)[:, :max_dims],
                "glap_spear": _norm_laplacian_from_dist(D_spear)[:, :max_dims],
                "knn_cos": knn_cos[:, :max_dims],
                "pca_cos": _sim_pca_coords(D_cos, max_dims=max_dims),
            })

        return bank

    def _cluster_for_k(
        self,
        bank: dict[str, np.ndarray],
        k: int,
        n: int,
        seed: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, dict[str, Any]]:
        """Generate multi-scale partitions in spectral/PCA views and fuse via floored weighted consensus."""
        kk = min(max(2, int(k)), max(2, n - 1)) if n > 2 else 1
        d_mid = min(n - 1, max(kk + 3, int(round(0.05 * n))))
        d_hi = min(n - 1, max(d_mid + 2, min(16, int(round(0.08 * n)))))
        d_k = min(n - 1, max(2, kk))
        d_k2 = min(n - 1, max(kk + 2, 4))

        base_labels: list[np.ndarray] = []
        base_spaces: list[np.ndarray] = []

        # 1. Global RBF Laplacians across mid/high eigenvector bands (recovers sparse/heavy-tail modes).
        for v_idx, key in enumerate(["glap_rob", "glap_cos", "glap_spear"]):
            if key not in bank:
                continue
            Z = bank[key]
            for d_req in (d_mid, d_hi):
                Zd = Z[:, : min(d_req, Z.shape[1])]
                lbl = KMeans(n_clusters=kk, n_init=5, max_iter=100, random_state=seed + 13 * v_idx + d_req).fit_predict(Zd)
                base_labels.append(lbl.astype(int))
                base_spaces.append(Zd)

        # 2. Local self-tuning k-NN Laplacians at exact k (Ng-Jordan-Weiss row-normalized) and k+2.
        for v_idx, key in enumerate(["knn_rob", "knn_cos"]):
            if key not in bank:
                continue
            Z = bank[key]
            for d_req in (d_k, d_k2):
                Zd = Z[:, : min(d_req, Z.shape[1])]
                if d_req == d_k:
                    rn = np.linalg.norm(Zd, axis=1, keepdims=True)
                    Zd = np.where(rn > 1e-12, Zd / np.maximum(rn, 1e-12), Zd)
                lbl = KMeans(n_clusters=kk, n_init=5, max_iter=100, random_state=seed + 41 * v_idx + d_req).fit_predict(Zd)
                base_labels.append(lbl.astype(int))
                base_spaces.append(Zd)

        # 3. Screened Similarity-PCA + hierarchical Ward views.
        for key in ("pca_rob", "pca_cos"):
            if key not in bank:
                continue
            Zp = bank[key][:, : min(d_k2, bank[key].shape[1])]
            lbl_w = AgglomerativeClustering(n_clusters=kk, linkage="ward").fit_predict(Zp).astype(int)
            base_labels.append(lbl_w)
            base_spaces.append(Zp)

        M = len(base_labels)
        A_list = [coassociation_matrix(lbl)[0] for lbl in base_labels]
        A_bar = np.mean(A_list, axis=0)

        if self.variant == "uniform" or M <= 1:
            w = np.full(M, 1.0 / max(1, M), dtype=np.float64)
            H_w = A_bar.copy()
            H_net = np.clip(H_w, 0.0, 1.0)
        else:
            raw_scores = np.zeros(M, dtype=np.float64)
            for m in range(M):
                frob_err = float(np.mean((A_list[m] - A_bar) ** 2))
                lbl_m = base_labels[m]
                Zm = base_spaces[m]
                sil_m = 0.0
                if len(np.unique(lbl_m)) >= 2 and n > len(np.unique(lbl_m)):
                    try:
                        sil_m = float(silhouette_score(Zm, lbl_m))
                    except Exception:
                        sil_m = 0.0
                raw_scores[m] = -self.beta_weight * frob_err + 1.5 * sil_m

            raw_scores = raw_scores - np.max(raw_scores)
            w_soft = np.exp(raw_scores)
            w_soft /= max(float(np.sum(w_soft)), 1e-12)
            # Mix with 0.30 uniform floor so minority metric/manifold winners stay active.
            w = 0.70 * w_soft + 0.30 * (1.0 / float(M))
            w /= float(np.sum(w))

            H_w = np.zeros((n, n), dtype=np.float64)
            D_H = np.zeros((n, n), dtype=np.float64)
            for m in range(M):
                H_w += w[m] * A_list[m]
                D_H += w[m] * (1.0 - A_list[m])
            # Penalize persistent pairwise disagreement (D_H) to sharpen consensus boundaries.
            H_net = np.clip(H_w - self.alpha_dissim * D_H, 0.0, 1.0)

        np.fill_diagonal(H_net, 1.0)
        np.fill_diagonal(H_w, 1.0)
        D_cons = np.clip(1.0 - 0.5 * (H_net + H_net.T), 0.0, 1.0)
        np.fill_diagonal(D_cons, 0.0)

        if self.consensus_linkage == "ward":
            eigvals, eigvecs = np.linalg.eigh(0.5 * (H_net + H_net.T))
            idx_top = np.argsort(eigvals)[::-1][: min(max(kk + 2, 4), n)]
            H_emb = eigvecs[:, idx_top] * np.sqrt(np.maximum(eigvals[idx_top], 0.0))[None, :]
            final_lbl = AgglomerativeClustering(n_clusters=kk, linkage="ward").fit_predict(H_emb).astype(int)
        else:
            link = self.consensus_linkage if self.consensus_linkage in ("complete", "average", "single") else "complete"
            final_lbl = AgglomerativeClustering(n_clusters=kk, metric="precomputed", linkage=link).fit_predict(D_cons).astype(int)

        _, remapped = np.unique(final_lbl, return_inverse=True)
        final_lbl = remapped.astype(int)

        # Label-free K-selection objective: fixed-geometry Silhouette + weighted co-association crispness
        tri = H_w[np.triu_indices(n, k=1)]
        pac = float(np.mean((tri > 0.15) & (tri < 0.85))) if len(tri) > 0 else 1.0
        D_hw = np.clip(1.0 - 0.5 * (H_w + H_w.T), 0.0, 1.0)
        np.fill_diagonal(D_hw, 0.0)
        sil_cons = 0.0
        sil_geom = 0.0
        if len(np.unique(final_lbl)) >= 2 and n > len(np.unique(final_lbl)):
            try:
                sil_cons = float(silhouette_score(D_hw, final_lbl, metric="precomputed"))
            except Exception:
                sil_cons = 0.0
            geom_sils = []
            for key in ("pca_rob", "pca_cos"):
                if key in bank:
                    try:
                        Zv = bank[key][:, : min(12, bank[key].shape[1])]
                        geom_sils.append(float(silhouette_score(Zv, final_lbl)))
                    except Exception:
                        pass
            sil_geom = float(np.mean(geom_sils)) if geom_sils else sil_cons

        q_score = 0.65 * sil_geom + 0.35 * (sil_cons * (1.0 - 0.5 * pac))
        diag = {"weights": w, "pac": pac, "sil_cons": sil_cons, "sil_geom": sil_geom, "n_base_views": M, "H_net": H_net}
        return final_lbl, H_net, D_cons, float(q_score), diag

    def fit(self, X: np.ndarray, n_clusters: int | None = None, seed: int = 42, **kwargs: Any) -> DualLapEC:
        """Fit DualLap-EC on X, selecting K automatically via PAC + Silhouette if n_clusters is None."""
        t0 = time.perf_counter()
        X_clean = sanitize_input(X)
        n, p = X_clean.shape

        if n <= 2:
            self.labels_ = np.zeros(n, dtype=int)
            self.runtime_sec_ = float(time.perf_counter() - t0)
            self.reliability_ = {
                "n_clusters_found": int(len(np.unique(self.labels_))),
                "runtime_sec": self.runtime_sec_,
                "noise_frac": 0.0,
            }
            return self

        k_max = int(kwargs.get("k_max", min(10, n - 1)))
        k_hint = min(max(2, int(n_clusters)), n) if n_clusters is not None else max(2, k_max)
        bank = self._build_spectral_bank(X_clean, k_hint_max=k_hint)

        if n_clusters is not None:
            k_use = min(max(2, int(n_clusters)), n)
            lbl, H_net, D_cons, q_score, diag = self._cluster_for_k(bank, k_use, n, seed)
        else:
            hi_k = max(2, min(k_max, n - 1))
            best_q = -float("inf")
            best_res = None
            for kc in range(2, hi_k + 1):
                res = self._cluster_for_k(bank, kc, n, seed + 5 * kc)
                if res[3] > best_q:
                    best_q = res[3]
                    best_res = res
            lbl, H_net, D_cons, q_score, diag = best_res

        self.labels_ = lbl.astype(int)
        self.runtime_sec_ = float(time.perf_counter() - t0)
        self.reliability_ = {
            "consensus_matrix": H_net,
            "partition_weights": diag["weights"],
            "feature_weights": self._feature_weights_,
            "pac": diag["pac"],
            "sil_consensus": diag["sil_cons"],
            "q_score_k": q_score,
            "n_base_views": diag["n_base_views"],
            "n_clusters_found": int(len(np.unique(self.labels_))),
            "noise_frac": 0.0,
            "runtime_sec": self.runtime_sec_,
        }
        return self


V3_NEWALGO_NAMES: list[str] = [
    "specdual_ec",
    "specdual_noscreen",
    "specdual_uniform",
    "specdual_euconly",
]


def build_v3_newalgo_suite(
    screen_gamma: float = 0.8,
    alpha_dissim: float = 0.30,
    beta_weight: float = 1.5,
    knn_k_frac: float = 0.06,
    top_spear_cap: int = 1500,
    consensus_linkage: str = "average",
) -> dict[str, ClusteringMethod]:
    """Build primary DualLap-EC and its three matched ablation variants."""
    kw = dict(
        screen_gamma=screen_gamma,
        alpha_dissim=alpha_dissim,
        beta_weight=beta_weight,
        knn_k_frac=knn_k_frac,
        top_spear_cap=top_spear_cap,
        consensus_linkage=consensus_linkage,
    )
    return {
        "specdual_ec": DualLapEC(variant="full", **kw),
        "specdual_noscreen": DualLapEC(variant="noscreen", **kw),
        "specdual_uniform": DualLapEC(variant="uniform", **kw),
        "specdual_euconly": DualLapEC(variant="euconly", **kw),
    }
