"""Benchmark DMSC_GLS against 9 classical and consensus clustering baselines."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import cdist, pdist, squareform
from scipy.stats import rankdata
from sklearn.cluster import HDBSCAN, AgglomerativeClustering, KMeans, SpectralClustering
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.loader import load_dataset
from src.common.preprocessing import standardize_stage_p2


def _load_full_suite_datasets() -> tuple[list[tuple[str, str]], pd.DataFrame]:
    ab = pd.read_csv(ROOT / "results" / "ablation_benchmarks.csv")
    sub = ab[ab["suite"].isin(["cohort", "synthetic", "synthetic_batch"]) & (ab["regime"] == "fixed_k")].copy()
    ds_meta = sub[["dataset", "suite"]].drop_duplicates().sort_values(["suite", "dataset"])
    return list(zip(ds_meta["dataset"], ds_meta["suite"])), sub


def _run_monti_cc(X: np.ndarray, k: int, seed: int = 42, n_boot: int = 20) -> np.ndarray:
    n = X.shape[0]
    rng = np.random.default_rng(seed)
    X_use = PCA(n_components=min(n - 1, 50), random_state=seed).fit_transform(X) if X.shape[1] > 100 else X
    M_cnt = np.zeros((n, n), dtype=np.float32)
    M_co = np.zeros((n, n), dtype=np.float32)
    n_sub = max(k + 2, int(0.8 * n))
    for b in range(n_boot):
        idx = rng.choice(n, size=n_sub, replace=False)
        lbl = KMeans(n_clusters=k, n_init=3, max_iter=50, random_state=seed + b).fit_predict(X_use[idx])
        co = (lbl[:, None] == lbl[None, :]).astype(np.float32)
        M_co[np.ix_(idx, idx)] += co
        M_cnt[np.ix_(idx, idx)] += 1.0
    H = np.divide(M_co, np.maximum(M_cnt, 1.0))
    np.fill_diagonal(H, 1.0)
    D = np.clip(1.0 - H, 0.0, 1.0)
    np.fill_diagonal(D, 0.0)
    Z = linkage(squareform(D, checks=False), method="average")
    return fcluster(Z, t=k, criterion="maxclust") - 1


def _run_sc3_bulk(X: np.ndarray, k: int, seed: int = 42) -> np.ndarray:
    n, p = X.shape
    D_euc = squareform(pdist(X, metric="euclidean"))
    Xc = X - X.mean(axis=1, keepdims=True)
    Xn = Xc / np.maximum(np.linalg.norm(Xc, axis=1, keepdims=True), 1e-12)
    D_pear = np.clip(1.0 - np.clip(Xn @ Xn.T, -1.0, 1.0), 0.0, 2.0)
    Xr = rankdata(X, axis=1) if p >= 15 else rankdata(X, axis=0)
    Xrc = Xr - Xr.mean(axis=1, keepdims=True)
    Xrn = Xrc / np.maximum(np.linalg.norm(Xrc, axis=1, keepdims=True), 1e-12)
    D_spear = np.clip(1.0 - np.clip(Xrn @ Xrn.T, -1.0, 1.0), 0.0, 2.0)

    d_lo = max(2, int(round(0.04 * n)))
    d_hi = max(d_lo + 1, min(n - 1, int(round(0.07 * n))))
    dims = sorted({d_lo, d_hi})
    A_sum = np.zeros((n, n), dtype=np.float32)
    cnt = 0
    for D_mat in (D_euc, D_pear, D_spear):
        scale = float(np.max(D_mat)) + 1e-12
        A = np.exp(-D_mat / scale)
        np.fill_diagonal(A, 0.0)
        d = np.where(A.sum(1) > 1e-12, 1.0 / np.sqrt(np.maximum(A.sum(1), 1e-12)), 0.0)
        L = np.eye(n) - (d[:, None] * A) * d[None, :]
        _, evecs = np.linalg.eigh(0.5 * (L + L.T))
        for dm in dims:
            lbl = KMeans(n_clusters=k, n_init=5, max_iter=60, random_state=seed + cnt).fit_predict(evecs[:, 1 : dm + 1])
            A_sum += (lbl[:, None] == lbl[None, :]).astype(np.float32)
            cnt += 1
    H = A_sum / max(1, cnt)
    D = np.clip(1.0 - H, 0.0, 1.0)
    np.fill_diagonal(D, 0.0)
    Z = linkage(squareform(D, checks=False), method="average")
    return fcluster(Z, t=k, criterion="maxclust") - 1


def _run_safe_hc(X: np.ndarray, k: int, seed: int = 42) -> np.ndarray:
    n = X.shape[0]
    X_use = PCA(n_components=min(n - 1, 50), random_state=seed).fit_transform(X) if X.shape[1] > 100 else X
    l_km = KMeans(n_clusters=k, n_init=5, random_state=seed).fit_predict(X_use)
    l_ward = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X_use)
    l_gmm = GaussianMixture(n_components=k, covariance_type="diag", n_init=2, reg_covar=1e-4, random_state=seed).fit_predict(X_use)
    l_sp = SpectralClustering(n_clusters=k, affinity="nearest_neighbors", n_neighbors=min(n - 1, 12), random_state=seed).fit_predict(X_use)
    H = np.zeros((n, n), dtype=np.float32)
    for lbl in (l_km, l_ward, l_gmm, l_sp):
        H += (lbl[:, None] == lbl[None, :]).astype(np.float32) / 4.0
    D = np.clip(1.0 - H, 0.0, 1.0)
    np.fill_diagonal(D, 0.0)
    Z = linkage(squareform(D, checks=False), method="average")
    return fcluster(Z, t=k, criterion="maxclust") - 1


def _run_cohirf_ref(X: np.ndarray, k: int, seed: int = 42, n_reps: int = 10) -> np.ndarray:
    """Reference CoHiRF-style Consensus Hierarchical Random Features (multi-projection + contraction)."""
    n, p = X.shape
    rng = np.random.default_rng(seed)
    n_proj = max(4, min(p, int(np.ceil(np.sqrt(p) * 2))))
    # Co-association on random feature subsets -> medoid/prototype contraction if n > 1000
    k_over = min(n - 1, max(k * 2, 8))
    if n > 1500:
        # Representative contraction via fast KMeans prototypes (m = 256)
        m = 256
        proto_lbl = KMeans(n_clusters=m, n_init=1, max_iter=15, random_state=seed).fit_predict(X[:, : min(p, 32)])
        centers = np.vstack([X[proto_lbl == c].mean(axis=0) for c in range(m) if np.any(proto_lbl == c)])
        m_eff = centers.shape[0]
        H = np.zeros((m_eff, m_eff), dtype=np.float32)
        for r in range(n_reps):
            cols = rng.choice(p, size=n_proj, replace=False) if n_proj < p else np.arange(p)
            lbl = KMeans(n_clusters=min(k_over, m_eff - 1), n_init=3, random_state=seed + r).fit_predict(centers[:, cols])
            H += (lbl[:, None] == lbl[None, :]).astype(np.float32) / float(n_reps)
        D = np.clip(1.0 - H, 0.0, 1.0)
        np.fill_diagonal(D, 0.0)
        y_c = fcluster(linkage(squareform(D, checks=False), method="average"), t=k, criterion="maxclust") - 1
        return y_c[np.argmin(cdist(X, centers), axis=1)]

    H = np.zeros((n, n), dtype=np.float32)
    for r in range(n_reps):
        cols = rng.choice(p, size=n_proj, replace=False) if n_proj < p else np.arange(p)
        lbl = KMeans(n_clusters=k_over, n_init=3, random_state=seed + r).fit_predict(X[:, cols])
        H += (lbl[:, None] == lbl[None, :]).astype(np.float32) / float(n_reps)
    D = np.clip(1.0 - H, 0.0, 1.0)
    np.fill_diagonal(D, 0.0)
    Z = linkage(squareform(D, checks=False), method="average")
    return fcluster(Z, t=k, criterion="maxclust") - 1


def main() -> None:
    ds_list, ab_sub = _load_full_suite_datasets()
    rows = []

    # Include DMSC_GLS, DMS_EC, and RC_GLS exact fixed_k results from ablation_benchmarks.csv
    for m_suite in ("DMSC_GLS", "DMS_EC", "RC_GLS"):
        m_df = ab_sub[(ab_sub["method"] == m_suite) & (ab_sub["status"] == "SUCCESS")]
        for _, r in m_df.iterrows():
            rows.append({
                "dataset": r["dataset"],
                "suite": r["suite"],
                "n": int(r["n"]),
                "p": int(r["p"]),
                "k_true": int(r["k_true"]),
                "method": m_suite,
                "ari": round(float(r["ari"]), 4),
                "runtime_sec": round(float(r["runtime_sec"]), 3),
            })

    for idx_ds, (ds, suite_name) in enumerate(ds_list, 1):
        X_raw, y, meta = load_dataset(ds)
        X = standardize_stage_p2(X_raw)
        n, p = X.shape
        k = int(meta["k_true"])
        X_pca = PCA(n_components=min(n - 1, 50), random_state=42).fit_transform(X) if p > 100 else X

        single_algos = [
            ("kmeans", lambda: KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(X)),
            ("gmm", lambda: GaussianMixture(n_components=k, covariance_type="diag", n_init=3, reg_covar=1e-4, random_state=42).fit_predict(X_pca)),
            ("agglomerative", lambda: AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)),
            ("spectral", lambda: SpectralClustering(n_clusters=k, affinity="nearest_neighbors", n_neighbors=min(n - 1, 15), random_state=42).fit_predict(X_pca)),
            ("hdbscan", lambda: HDBSCAN(min_cluster_size=max(5, n // (3 * k))).fit_predict(X_pca)),
            ("cohirf_ref", lambda: _run_cohirf_ref(X, k, seed=42)),
        ]
        # Dense O(n^2)/O(n^3) consensus baselines skipped on n > 2000 (thyroid_ann)
        if n <= 2000:
            single_algos.extend([
                ("monti_cc", lambda: _run_monti_cc(X, k, seed=42)),
                ("sc3_bulk", lambda: _run_sc3_bulk(X, k, seed=42)),
                ("safe_hc", lambda: _run_safe_hc(X, k, seed=42)),
            ])
        for mname, fn in single_algos:
            t0 = time.perf_counter()
            lbl = fn()
            dt = time.perf_counter() - t0
            rows.append({
                "dataset": ds,
                "suite": suite_name,
                "n": n,
                "p": p,
                "k_true": k,
                "method": mname,
                "ari": round(float(adjusted_rand_score(y, lbl)), 4),
                "runtime_sec": round(dt, 3),
            })
        if idx_ds % 10 == 0 or idx_ds == len(ds_list):
            print(f"[{idx_ds}/{len(ds_list)}] Done {ds}", flush=True)

    df = pd.DataFrame(rows)
    out_csv = ROOT / "results" / "external_baselines_comparison.csv"
    df.to_csv(out_csv, index=False)

    # Compute unbiased method-level ranking across ALL 55 datasets
    piv = df.pivot(index="dataset", columns="method", values="ari")
    ranks = piv.rank(axis=1, ascending=False, method="average")
    suite_map = df.drop_duplicates("dataset").set_index("dataset")["suite"]

    summary_rows = []
    for m in piv.columns:
        col = piv[m]
        c_cohort = col[suite_map == "cohort"]
        c_synth = col[suite_map == "synthetic"]
        c_batch = col[suite_map == "synthetic_batch"]
        r_col = ranks[m]
        summary_rows.append({
            "method": m,
            "n_datasets": int(col.notna().sum()),
            "mean_rank": round(float(r_col.mean()), 2),
            "wins_1st": int((r_col <= 1.5).sum()),
            "top3_finishes": int((r_col <= 3.0).sum()),
            "all55_median_ari": round(float(col.median()), 4),
            "all55_mean_ari": round(float(col.mean()), 4),
            "cohort42_median_ari": round(float(c_cohort.median()), 4),
            "cohort42_mean_ari": round(float(c_cohort.mean()), 4),
            "synth9_median_ari": round(float(c_synth.median()), 4),
            "batch4_median_ari": round(float(c_batch.median()), 4),
            "total_runtime_sec": round(float(df[df["method"] == m]["runtime_sec"].sum()), 2),
        })
    sum_df = pd.DataFrame(summary_rows).sort_values(["mean_rank", "all55_median_ari"], ascending=[True, False])
    sum_csv = ROOT / "results" / "method_ranking_summary.csv"
    sum_df.to_csv(sum_csv, index=False)
    print("\n=== FULL-SUITE METHOD RANKING (ALL 55 DATASETS: 42 COHORTS + 13 SYNTHETICS) ===")
    print(sum_df.to_string(index=False))


if __name__ == "__main__":
    main()
