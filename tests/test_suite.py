"""Test suite for DualLap-EC, ConforGLS, SR-ABGC, MultiView-SVD, RMT-GLS, and dataset loader."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.loader import get_manifest, list_datasets, load_dataset
from src.runner import MethodName, MethodResult, run_method

ALL_METHODS: tuple[MethodName, ...] = (
    "DualLap-EC",
    "ConforGLS",
    "SR-ABGC",
    "MultiView-SVD",
    "RMT-GLS",
)
SPECTRAL_METHODS: frozenset[MethodName] = frozenset(
    ("DualLap-EC", "ConforGLS", "MultiView-SVD", "RMT-GLS")
)
BLOB_ARI_METHODS: frozenset[MethodName] = frozenset(
    ("SR-ABGC", "MultiView-SVD", "RMT-GLS")
)


def _assert_valid_result(
    res: MethodResult,
    n_samples: int,
    expected_k: int | None,
) -> None:
    """Assert basic structural validity of a clustering result."""
    assert res.labels.shape == (n_samples,)
    assert np.all(np.isfinite(res.labels))
    assert res.k_estimated >= 2
    if expected_k is not None:
        assert res.k_estimated == expected_k


def test_dataset_inventory() -> None:
    """Verify real cohort manifest (47) and synthetic dataset inventory (13)."""
    manifest = get_manifest()
    avail = list_datasets()
    assert len(manifest) == 47
    assert len(avail["synthetic"]) == 13

    X_s, y_s, meta_s = load_dataset("synth_multifactor_batch")
    assert X_s.shape == (meta_s["n_samples"], meta_s["n_features"])
    assert len(y_s) == meta_s["n_samples"]

    if avail["cohorts"]:
        assert len(avail["cohorts"]) == 47
        for ds in (
            "wine",
            "mice_protein",
            "leukemia_golub",
            "chemo_taxane",
            "bladderbatch",
            "dry_bean",
            "har",
            "covertype",
            "cifar10",
            "unsw_nb15",
        ):
            X, y, meta = load_dataset(ds)
            assert X.shape == (meta["n_samples"], meta["n_features"])
            assert len(y) == meta["n_samples"]


@pytest.mark.parametrize("method", ALL_METHODS)
def test_all_methods_on_heavytail(method: MethodName) -> None:
    """Verify all 5 methods on synth_v3_heavytail under fixed_k and unknown_k."""
    X, y, meta = load_dataset("synth_v3_heavytail")

    res_fixed = run_method(method, X, n_clusters=meta["k_true"], seed=42)
    # Spectral/consensus methods honor fixed_k and are expected to exceed ARI 0.5 on heavy-tail
    if method in SPECTRAL_METHODS:
        _assert_valid_result(res_fixed, X.shape[0], meta["k_true"])
        assert adjusted_rand_score(y, res_fixed.labels) > 0.5
    else:
        _assert_valid_result(res_fixed, X.shape[0], None)

    res_unk = run_method(method, X, n_clusters=None, seed=42)
    _assert_valid_result(res_unk, X.shape[0], None)


@pytest.mark.parametrize("method", ALL_METHODS)
def test_all_methods_on_blobs(method: MethodName) -> None:
    """Verify all 5 methods on isotropic blobs under fixed_k and unknown_k."""
    X, y = make_blobs(
        n_samples=300,
        n_features=12,
        centers=3,
        cluster_std=0.8,
        random_state=42,
    )

    res_fixed = run_method(method, X, n_clusters=3, seed=42)
    _assert_valid_result(res_fixed, X.shape[0], 3)
    if method in BLOB_ARI_METHODS:
        assert adjusted_rand_score(y, res_fixed.labels) > 0.5

    res_unk = run_method(method, X, n_clusters=None, seed=42)
    _assert_valid_result(res_unk, X.shape[0], None)


def test_sr_abgc_and_rmt_gls_large_n_scaling() -> None:
    """Verify large-N O(N) scaling, runtime < 15s, and ARI > 0.90 at n=20,000."""
    X, y = make_blobs(
        n_samples=20000,
        n_features=20,
        centers=4,
        cluster_std=1.0,
        random_state=42,
    )
    for method in ("SR-ABGC", "RMT-GLS"):
        res = run_method(method, X, n_clusters=4, seed=42)
        _assert_valid_result(res, X.shape[0], 4)
        assert res.runtime_sec < 15.0
        assert adjusted_rand_score(y, res.labels) > 0.90
        if method == "RMT-GLS":
            # Large-N datasets (N=20,000) must route through the O(N) bipartite anchor path
            assert res.extra["regime_path"] == "bipartite_anchor_O(N)"


def test_input_validation() -> None:
    """Verify error handling for invalid method names and dataset IDs."""
    X, _ = make_blobs(n_samples=60, n_features=5, centers=3, random_state=42)
    with pytest.raises(ValueError, match="Unknown method"):
        run_method("UnknownMethod", X)  # type: ignore[arg-type]

    with pytest.raises(KeyError, match="Unknown dataset_id"):
        load_dataset("nonexistent_dataset_id")
