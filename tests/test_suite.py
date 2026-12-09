"""Test suite for SpecDual, ConforGLS, ParesClust, AdaptiveSpec, and unified dataset loader."""

from __future__ import annotations

import sys
from pathlib import Path

from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.loader import get_manifest, list_datasets, load_dataset
from src.runner import run_method


def test_dataset_inventory() -> None:
    manifest = get_manifest()
    avail = list_datasets()
    assert len(manifest) == 47
    assert len(avail["synthetic"]) == 13

    X_s, y_s, meta_s = load_dataset("synth_multifactor_batch")
    assert X_s.shape[0] == len(y_s) == meta_s["n_samples"]

    if avail["cohorts"]:
        assert len(avail["cohorts"]) == 47
        for ds in ("wine", "mice_protein", "leukemia_golub", "chemo_taxane", "bladderbatch", "dry_bean", "har", "covertype", "cifar10", "unsw_nb15"):
            X, y, meta = load_dataset(ds)
            assert X.shape[0] == len(y) == meta["n_samples"]
            assert X.shape[1] == meta["n_features"]


def test_spectral_methods_on_heavytail() -> None:
    X, y, meta = load_dataset("synth_v3_heavytail")
    for method in ("SpecDual", "ConforGLS", "PrismNACC", "AdaptiveSpec"):
        res_fixed = run_method(method, X, n_clusters=meta["k_true"], seed=42)
        assert len(res_fixed.labels) == X.shape[0]
        assert res_fixed.k_estimated == meta["k_true"]
        assert adjusted_rand_score(y, res_fixed.labels) > 0.5

        res_unk = run_method(method, X, n_clusters=None, seed=42)
        assert len(res_unk.labels) == X.shape[0]
        assert res_unk.k_estimated >= 2


def test_pares_clust_and_adaptive_spec_large_n_scaling() -> None:
    X, y = make_blobs(n_samples=20000, n_features=20, centers=4, cluster_std=1.0, random_state=42)
    for method in ("ParesClust", "AdaptiveSpec"):
        res = run_method(method, X, n_clusters=4, seed=42)
        assert res.runtime_sec < 15.0
        assert adjusted_rand_score(y, res.labels) > 0.90
        if method == "AdaptiveSpec":
            assert res.extra["regime_path"] == "bipartite_anchor_O(N)"
