"""Test suite for DMS_EC, RC_GLS, DMSC_GLS, and unified dataset loader."""

from __future__ import annotations

import sys
from pathlib import Path

from sklearn.metrics import adjusted_rand_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.loader import get_manifest, list_datasets, load_dataset
from src.runner import run_method


def test_dataset_inventory() -> None:
    manifest = get_manifest()
    avail = list_datasets()
    assert len(manifest) == 42
    assert len(avail["synthetic"]) == 13

    # Verify synthetic loading works in all environments (including fresh CI clones)
    X_s, y_s, meta_s = load_dataset("synth_multifactor_batch")
    assert X_s.shape[0] == len(y_s) == meta_s["n_samples"]

    # Verify local cohorts when downloaded
    if avail["cohorts"]:
        assert len(avail["cohorts"]) == 42
        for ds in ("wine", "mice_protein", "leukemia_golub", "chemo_taxane", "bladderbatch"):
            X, y, meta = load_dataset(ds)
            assert X.shape[0] == len(y) == meta["n_samples"]
            assert X.shape[1] == meta["n_features"]


def test_all_three_methods_fixed_and_unknown_k() -> None:
    X, y, meta = load_dataset("synth_v3_heavytail")
    for method in ("DMS_EC", "RC_GLS", "DMSC_GLS"):
        res_fixed = run_method(method, X, n_clusters=meta["k_true"], seed=42)
        assert len(res_fixed.labels) == X.shape[0]
        assert res_fixed.k_estimated == meta["k_true"]
        assert adjusted_rand_score(y, res_fixed.labels) > 0.5

        res_unk = run_method(method, X, n_clusters=None, seed=42)
        assert len(res_unk.labels) == X.shape[0]
        assert res_unk.k_estimated >= 2
