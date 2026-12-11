"""Shared numerical, consensus, alignment, and validity utilities."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist, pdist, squareform
from sklearn.cluster import AgglomerativeClustering, SpectralClustering
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)


def sanitize_input(X: np.ndarray) -> np.ndarray:
    """Replace NaN/Inf safely and ensure float64 2D array."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {X.shape}.")
    if not np.isfinite(X).all():
        col_med = np.nanmedian(np.where(np.isfinite(X), X, np.nan), axis=0)
        col_med = np.where(np.isfinite(col_med), col_med, 0.0)
        bad = ~np.isfinite(X)
        X = X.copy()
        rows, cols = np.where(bad)
        X[rows, cols] = col_med[cols]
    return X


def coassociation_matrix(
    labels: np.ndarray,
    present_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute n x n co-association matrix A and pairwise observation mask M.

    Parameters
    ----------
    labels:
        1D array of length n. Samples absent from a subsampled view should have
        ``present_mask[i] == False`` (or ``labels[i] < 0``).
    present_mask:
        Optional boolean array of shape (n,).

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Co-association matrix ``A`` and pairwise observation mask ``M``.
    """
    if present_mask is None:
        present = labels >= 0
    else:
        present = np.asarray(present_mask, dtype=bool) & (labels >= 0)

    M = np.outer(present, present).astype(np.float64)
    same = (labels[:, None] == labels[None, :]).astype(np.float64)
    A = same * M
    np.fill_diagonal(A, present.astype(np.float64))
    return A, M


def align_labels(ref_labels: np.ndarray, target_labels: np.ndarray) -> np.ndarray:
    """Align ``target_labels`` cluster IDs to ``ref_labels`` using Hungarian matching."""
    ref = np.asarray(ref_labels, dtype=int)
    tgt = np.asarray(target_labels, dtype=int)
    valid = (ref >= 0) & (tgt >= 0)
    if not np.any(valid):
        return tgt.copy()

    ref_u = np.unique(ref[valid])
    tgt_u = np.unique(tgt[valid])
    cost = np.zeros((len(tgt_u), len(ref_u)), dtype=np.float64)
    for i, tc in enumerate(tgt_u):
        t_mask = valid & (tgt == tc)
        for j, rc in enumerate(ref_u):
            cost[i, j] = np.sum(t_mask & (ref == rc))

    # Maximize total cluster overlap via Hungarian matching; assign fresh IDs to unmatched clusters
    r_ind, c_ind = linear_sum_assignment(-cost)
    mapping = {int(tgt_u[ri]): int(ref_u[ci]) for ri, ci in zip(r_ind, c_ind)}
    next_id = int(max(ref_u.max(), tgt_u.max()) + 1)
    for tc in tgt_u:
        if int(tc) not in mapping:
            mapping[int(tc)] = next_id
            next_id += 1

    out = tgt.copy()
    for i, val in enumerate(tgt):
        if val >= 0:
            out[i] = mapping[int(val)]
    return out


def extract_clusters_from_consensus(
    H: np.ndarray,
    n_clusters: int,
    seed: int = 42,
    method: str = "auto",
) -> np.ndarray:
    """Extract final cluster labels from an n x n similarity matrix ``H``."""
    n = H.shape[0]
    if n_clusters <= 1 or n <= 1:
        return np.zeros(n, dtype=int)
    k = min(n_clusters, n)

    H_sym = 0.5 * (H + H.T)
    H_sym = np.clip(H_sym, 0.0, None)
    np.fill_diagonal(H_sym, 1.0)

    if np.allclose(H_sym, H_sym[0, 0]):
        return np.arange(n, dtype=int) % k

    if method in ("auto", "spectral"):
        try:
            # Add tiny identity jitter for numerical stability on disconnected graphs
            H_aff = H_sym + 1e-6 * np.eye(n)
            sc = SpectralClustering(
                n_clusters=k,
                affinity="precomputed",
                assign_labels="kmeans",
                random_state=seed,
                n_init=10,
            )
            labels = sc.fit_predict(H_aff)
            if len(np.unique(labels)) >= min(2, k):
                return labels.astype(int)
        except Exception:
            pass

    max_val = max(float(H_sym.max()), 1.0)
    dist = np.clip(max_val - H_sym, 0.0, None)
    np.fill_diagonal(dist, 0.0)
    agg = AgglomerativeClustering(n_clusters=k, metric="precomputed", linkage="average")
    return agg.fit_predict(dist).astype(int)


def clustering_purity(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute purity score in [0, 1]."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)
    if n == 0:
        return 0.0
    total = 0
    for c in np.unique(y_pred):
        mask = y_pred == c
        _, counts = np.unique(y_true[mask], return_counts=True)
        total += int(counts.max())
    return float(total) / float(n)


def dunn_index(X: np.ndarray, labels: np.ndarray) -> float:
    """Compute Dunn index = min_inter_cluster_dist / max_intra_cluster_diameter."""
    unique_c = np.unique(labels)
    if len(unique_c) < 2:
        return 0.0

    # Pairwise distances across X
    D = squareform(pdist(X, metric="euclidean"))
    max_diam = 0.0
    clusters_idx = [np.where(labels == c)[0] for c in unique_c]
    for idx in clusters_idx:
        if len(idx) > 1:
            sub = D[np.ix_(idx, idx)]
            max_diam = max(max_diam, float(sub.max()))
    # Guard against degenerate zero-diameter clusters
    if max_diam <= 1e-12:
        return 0.0

    min_inter = np.inf
    for i in range(len(clusters_idx)):
        for j in range(i + 1, len(clusters_idx)):
            inter = D[np.ix_(clusters_idx[i], clusters_idx[j])]
            val = float(inter.min())
            if val < min_inter:
                min_inter = val

    if not np.isfinite(min_inter):
        return 0.0
    return float(min_inter / max_diam)


def compute_internal_metrics(X: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """Compute Silhouette, Davies-Bouldin, Calinski-Harabasz, and Dunn safely."""
    unique_c = np.unique(labels)
    if len(unique_c) < 2 or len(unique_c) >= len(labels):
        return {"silhouette": 0.0, "davies_bouldin": 10.0, "calinski_harabasz": 0.0, "dunn": 0.0}
    # Fall back to worst-case sentinels so degenerate partitions never abort evaluation
    try:
        sil = float(silhouette_score(X, labels))
    except Exception:
        sil = 0.0
    try:
        db = float(davies_bouldin_score(X, labels))
    except Exception:
        db = 10.0
    try:
        ch = float(calinski_harabasz_score(X, labels))
    except Exception:
        ch = 0.0
    try:
        dunn = float(dunn_index(X, labels))
    except Exception:
        dunn = 0.0
    return {"silhouette": sil, "davies_bouldin": db, "calinski_harabasz": ch, "dunn": dunn}


def compute_external_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute ARI, NMI, AMI, and Purity."""
    return {
        "ari": float(adjusted_rand_score(y_true, y_pred)),
        "nmi": float(normalized_mutual_info_score(y_true, y_pred)),
        "ami": float(adjusted_mutual_info_score(y_true, y_pred)),
        "purity": float(clustering_purity(y_true, y_pred)),
    }


def distance_to_medoids_features(X: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Create cluster-derived distance features (distance to each cluster centroid/medoid)."""
    unique_c = np.unique(labels)
    centroids = np.vstack([X[labels == c].mean(axis=0) for c in unique_c])
    return cdist(X, centroids, metric="euclidean")
