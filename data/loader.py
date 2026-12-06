"""Unified dataset loader for all real cohorts and 13 synthetic generators."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent
COHORTS_DIR = DATA_DIR / "cohorts"
SYNTHETIC_DIR = DATA_DIR / "synthetic"
MANIFEST_PATH = DATA_DIR / "manifest.json"


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def list_datasets() -> dict[str, list[str]]:
    """List all available real cohorts and synthetic generators."""
    cohorts = sorted(p.name for p in COHORTS_DIR.iterdir() if p.is_dir()) if COHORTS_DIR.is_dir() else []
    synthetic = [
        "synth_sparse_highdim",
        "synth_batch_shift",
        "synth_hetero_reliability",
        "synth_highdim_tnoise",
        "synth_imbalanced_omics",
        "synth_nonlinear_manifold",
        "synth_multifactor_batch",
        "synth_block_batch",
        "synth_nonlinear_batch",
        "synth_v3_sparse",
        "synth_v3_heavytail",
        "synth_v3_imbalanced",
        "synth_v3_nonlinear",
    ]
    return {"cohorts": cohorts, "synthetic": synthetic}


def get_manifest() -> dict[str, Any]:
    """Return metadata manifest for all real cohorts."""
    if MANIFEST_PATH.is_file():
        return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return {}


def load_dataset(dataset_id: str) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Load ``(X_raw, y_true, meta)`` for any real cohort or synthetic dataset."""
    cdir = COHORTS_DIR / dataset_id
    if cdir.is_dir():
        X = pd.read_parquet(cdir / "features.parquet").to_numpy(dtype=np.float64, copy=True)
        y = pd.read_csv(cdir / "labels.csv")["label_int"].to_numpy(dtype=np.int64)
        meta = json.loads((cdir / "metadata.json").read_text(encoding="utf-8"))
        return X, y, meta

    synth_v1 = {
        "synth_sparse_highdim": "generate_synth_sparse_highdim",
        "synth_batch_shift": "generate_synth_batch_shift",
        "synth_hetero_reliability": "generate_synth_hetero_reliability",
    }
    if dataset_id in synth_v1:
        mod = _load_module("v1_synth", SYNTHETIC_DIR / "v1_synthetic.py")
        res = getattr(mod, synth_v1[dataset_id])()
        X, y = np.asarray(res[0], dtype=np.float64), np.asarray(res[1], dtype=np.int64)
        return X, y, {"dataset_id": dataset_id, "n_samples": int(X.shape[0]), "n_features": int(X.shape[1]), "k_true": int(len(np.unique(y))), "source": "synthetic_v1"}

    synth_v2 = {
        "synth_highdim_tnoise": "generate_synth_highdim_tnoise",
        "synth_imbalanced_omics": "generate_synth_imbalanced_omics",
        "synth_nonlinear_manifold": "generate_synth_nonlinear_manifold",
    }
    if dataset_id in synth_v2:
        mod = _load_module("v2_synth", SYNTHETIC_DIR / "v2_synthetic.py")
        res = getattr(mod, synth_v2[dataset_id])()
        X, y = np.asarray(res[0], dtype=np.float64), np.asarray(res[1], dtype=np.int64)
        return X, y, {"dataset_id": dataset_id, "n_samples": int(X.shape[0]), "n_features": int(X.shape[1]), "k_true": int(len(np.unique(y))), "source": "synthetic_v2"}

    synth_v2_batch = {
        "synth_multifactor_batch": "generate_synth_multifactor_batch",
        "synth_block_batch": "generate_synth_block_batch",
        "synth_nonlinear_batch": "generate_synth_nonlinear_batch",
    }
    if dataset_id in synth_v2_batch:
        mod = _load_module("v2_batch_synth", SYNTHETIC_DIR / "v2_batch_synthetic.py")
        res = getattr(mod, synth_v2_batch[dataset_id])()
        X, y = np.asarray(res[0], dtype=np.float64), np.asarray(res[1], dtype=np.int64)
        return X, y, {"dataset_id": dataset_id, "n_samples": int(X.shape[0]), "n_features": int(X.shape[1]), "k_true": int(len(np.unique(y))), "source": "synthetic_v2_batch"}

    synth_v3 = {
        "synth_v3_sparse": "make_synth_v3_sparse",
        "synth_v3_heavytail": "make_synth_v3_heavytail",
        "synth_v3_imbalanced": "make_synth_v3_imbalanced",
        "synth_v3_nonlinear": "make_synth_v3_nonlinear",
    }
    if dataset_id in synth_v3:
        mod = _load_module("v3_synth", SYNTHETIC_DIR / "v3_synthetic.py")
        X, y = getattr(mod, synth_v3[dataset_id])()
        X_arr, y_arr = np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.int64)
        return X_arr, y_arr, {"dataset_id": dataset_id, "n_samples": int(X_arr.shape[0]), "n_features": int(X_arr.shape[1]), "k_true": int(len(np.unique(y_arr))), "source": "synthetic_v3"}

    raise KeyError(f"Unknown dataset_id {dataset_id!r}. Run list_datasets() to inspect available datasets.")
