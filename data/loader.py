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


_SYNTHETIC_REGISTRY: dict[str, tuple[str, str, str, str]] = {
    "synth_sparse_highdim": ("v1_synth", "v1_synthetic.py", "generate_synth_sparse_highdim", "synthetic_v1"),
    "synth_batch_shift": ("v1_synth", "v1_synthetic.py", "generate_synth_batch_shift", "synthetic_v1"),
    "synth_hetero_reliability": ("v1_synth", "v1_synthetic.py", "generate_synth_hetero_reliability", "synthetic_v1"),
    "synth_highdim_tnoise": ("v2_synth", "v2_synthetic.py", "generate_synth_highdim_tnoise", "synthetic_v2"),
    "synth_imbalanced_omics": ("v2_synth", "v2_synthetic.py", "generate_synth_imbalanced_omics", "synthetic_v2"),
    "synth_nonlinear_manifold": ("v2_synth", "v2_synthetic.py", "generate_synth_nonlinear_manifold", "synthetic_v2"),
    "synth_multifactor_batch": ("v2_batch_synth", "v2_batch_synthetic.py", "generate_synth_multifactor_batch", "synthetic_v2_batch"),
    "synth_block_batch": ("v2_batch_synth", "v2_batch_synthetic.py", "generate_synth_block_batch", "synthetic_v2_batch"),
    "synth_nonlinear_batch": ("v2_batch_synth", "v2_batch_synthetic.py", "generate_synth_nonlinear_batch", "synthetic_v2_batch"),
    "synth_v3_sparse": ("v3_synth", "v3_synthetic.py", "make_synth_v3_sparse", "synthetic_v3"),
    "synth_v3_heavytail": ("v3_synth", "v3_synthetic.py", "make_synth_v3_heavytail", "synthetic_v3"),
    "synth_v3_imbalanced": ("v3_synth", "v3_synthetic.py", "make_synth_v3_imbalanced", "synthetic_v3"),
    "synth_v3_nonlinear": ("v3_synth", "v3_synthetic.py", "make_synth_v3_nonlinear", "synthetic_v3"),
}


def _load_module(name: str, path: Path) -> Any:
    """Load a Python module dynamically from ``path``."""
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def list_datasets() -> dict[str, list[str]]:
    """List all available real cohorts and synthetic generators."""
    cohorts = sorted(p.name for p in COHORTS_DIR.iterdir() if p.is_dir()) if COHORTS_DIR.is_dir() else []
    return {"cohorts": cohorts, "synthetic": list(_SYNTHETIC_REGISTRY.keys())}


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

    if dataset_id in _SYNTHETIC_REGISTRY:
        mod_alias, filename, func_name, source_tag = _SYNTHETIC_REGISTRY[dataset_id]
        mod = _load_module(mod_alias, SYNTHETIC_DIR / filename)
        res = getattr(mod, func_name)()
        # v1/v2 generators return (X, y, meta), while v3 generators return (X, y)
        X = np.asarray(res[0], dtype=np.float64)
        y = np.asarray(res[1], dtype=np.int64)
        meta = {
            "dataset_id": dataset_id,
            "n_samples": int(X.shape[0]),
            "n_features": int(X.shape[1]),
            "k_true": int(len(np.unique(y))),
            "source": source_tag,
        }
        return X, y, meta

    raise KeyError(f"Unknown dataset_id {dataset_id!r}. Run list_datasets() to inspect available datasets.")
