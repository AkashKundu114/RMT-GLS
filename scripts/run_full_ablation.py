"""Comprehensive Ablation & Benchmark Suite for DMSC_GLS vs DMS_EC, RC_GLS, and Matched Ablations.

Evaluates:
  - All real cohorts in data/cohorts/ (including the core 23 cohorts and expanded cohorts)
  - All synthetic datasets in data/synthetic/ (v1, v2, v2_batch, v3)
  - Synthetic 3-batch location-scale shift stress suite across data/cohorts/ (EXP-05a)
  - Outlier detection stress suite (EXP-02b) across dense, high-dimensional, and anchor regimes
  - Large-n scaling suite (thyroid_ann n=3,772 and synthetic n=20,000) under fixed_k and unknown_k

Saves:
  - results/ablation_benchmarks.csv
  - results/ablation_summary.csv
  - results/ablation_report.md
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes
import os
import sys
import time
import tracemalloc
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.loader import list_datasets, load_dataset
from src.common.preprocessing import standardize_stage_p2
from src.methods.dmsc_gls import run_dmsc_gls
from src.runner import run_method

CORE_23_COHORTS = frozenset({
    "arrhythmia",
    "breast_cancer_wdbc",
    "breast_chin",
    "breast_vantveer",
    "cns_pomeroy",
    "colon_alon",
    "dermatology",
    "digits_10c",
    "dlbcl_shipp",
    "gcm_ramaswamy",
    "ionosphere",
    "leukemia_golub",
    "lung_bhattacharjee",
    "lung_gordon",
    "lymphoma3_alizadeh",
    "lymphoma9",
    "mice_protein",
    "mll_armstrong",
    "prostate_singh",
    "srbct_khan",
    "tcga_pancan_uci401",
    "thyroid_ann",
    "wine",
})

METHODS = (
    "DMS_EC",
    "RC_GLS",
    "DMSC_GLS",
    "DMSC_no_anchor",
    "DMSC_no_batch",
    "DMSC_no_gls",
    "DMSC_no_dms_views",
)

BATCH_COHORT_TARGETS = (
    "wine",
    "breast_cancer_wdbc",
    "dermatology",
    "leukemia_golub",
    "lung_gordon",
    "mice_protein",
    "tcga_pancan_uci401",
    "digits_10c",
)


def _get_process_peak_rss_mb() -> float:
    """Return OS process peak working set in MB (Windows GetProcessMemoryInfo)."""
    if sys.platform == "win32":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.wintypes.DWORD),
                ("PageFaultCount", ctypes.wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
        handle = k32.GetCurrentProcess()
        psapi = ctypes.windll.psapi
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.wintypes.HANDLE,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            ctypes.wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = ctypes.wintypes.BOOL
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            return float(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0)
    return float("nan")


def make_3batch_location_scale(
    X_raw: np.ndarray,
    y_true: np.ndarray,
    seed: int = 123,
    shift_sd: float = 1.8,
    scale_lo: float = 0.60,
    scale_hi: float = 1.70,
) -> np.ndarray:
    """Apply synthetic 3-batch additive + multiplicative location-scale shift to standardized cohort."""
    X = standardize_stage_p2(X_raw)
    rng = np.random.default_rng(seed)
    n, p = X.shape
    batch = np.empty(n, dtype=np.int64)
    for i in range(n):
        probs = np.roll([0.50, 0.30, 0.20], int(y_true[i]) % 3)
        batch[i] = int(rng.choice(3, p=probs))
    Xo = X.copy()
    for bid in (1, 2):
        mask = batch == bid
        if np.any(mask):
            sh = rng.normal(0.0, shift_sd, size=p)
            sc = rng.uniform(scale_lo, scale_hi, size=p)
            Xo[mask] = Xo[mask] * sc + sh
    return Xo


def make_exp02b_outlier_suite(seed: int = 99) -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray, int]]:
    """Construct EXP-02b outlier stress suite across dense, high-dimensional, and anchor regimes."""
    rng = np.random.default_rng(seed)
    suites = []
    for name, n_in, p_dim, n_out in (
        ("exp02b_dense", 225, 200, 15),
        ("exp02b_highdim", 200, 2000, 12),
        ("exp02b_anchor", 1900, 200, 100),
    ):
        y_in = np.repeat(np.arange(3, dtype=np.int64), n_in // 3)
        n_real = len(y_in)
        centers = rng.normal(0.0, 2.2, size=(3, 30))
        X_in = np.hstack([
            centers[y_in] + rng.normal(0.0, 0.65, size=(n_real, 30)),
            rng.normal(0.0, 1.0, size=(n_real, p_dim - 30)),
        ])
        X_out = rng.normal(0.0, 4.5, size=(n_out, p_dim))
        X_full = np.vstack([X_in, X_out])
        is_out = np.concatenate([np.zeros(n_real, dtype=np.int64), np.ones(n_out, dtype=np.int64)])
        suites.append((name, X_full, y_in, is_out, 3))
    return suites


def make_scale_20k_cohort(seed: int = 777) -> tuple[np.ndarray, np.ndarray, int]:
    """Generate n=20,000, p=40, K=5 synthetic scaling cohort."""
    rng = np.random.default_rng(seed)
    n, p, k = 20000, 40, 5
    y = np.repeat(np.arange(k, dtype=np.int64), n // k)
    centers = rng.normal(0.0, 2.5, size=(k, 16))
    X = np.hstack([
        centers[y] + rng.normal(0.0, 0.75, size=(n, 16)),
        rng.normal(0.0, 1.0, size=(n, p - 16)),
    ])
    perm = rng.permutation(n)
    return X[perm], y[perm], k


def _run_one_method(
    method: str,
    X_raw: np.ndarray,
    k_regime: str,
    k_target: int | None,
    seed: int = 42,
    standardize: bool = True,
) -> dict[str, Any]:
    """Dispatch baseline or DMSC_GLS ablation uniformly."""
    if method in ("DMS_EC", "RC_GLS", "DMSC_GLS"):
        k_arg = k_target if k_regime == "fixed_k" else None
        res = run_method(method, X_raw, n_clusters=k_arg, seed=seed, standardize=standardize)
        return {
            "labels": res.labels,
            "k_est": res.k_estimated,
            "runtime_sec": res.runtime_sec,
            "anom_score": res.anom_score,
            "batch_detected": res.extra.get("batch_detected", False),
            "anchor_mode": res.extra.get("anchor_mode", False),
            "gls_mode": res.extra.get("gls_mode", ""),
        }

    X_proc = standardize_stage_p2(X_raw) if standardize else np.asarray(X_raw, dtype=np.float64)
    kw: dict[str, Any] = {}
    if method == "DMSC_no_anchor":
        kw["use_anchor"] = False
    elif method == "DMSC_no_batch":
        kw["use_batch_deconfound"] = False
    elif method == "DMSC_no_gls":
        kw["use_gls"] = False
    elif method == "DMSC_no_dms_views":
        kw["use_dms_views"] = False
    else:
        raise ValueError(f"Unknown method: {method}")

    res = run_dmsc_gls(X_proc, k_regime=k_regime, k_target=k_target, seed=seed, **kw)
    return {
        "labels": res.labels,
        "k_est": res.k_estimated,
        "runtime_sec": res.runtime_sec,
        "anom_score": res.anom_score,
        "batch_detected": res.diagnostics.get("batch_detected", False),
        "anchor_mode": res.diagnostics.get("anchor_mode", False),
        "gls_mode": res.diagnostics.get("gls_mode", ""),
    }


def _isolated_20k_rss_worker(seed: int) -> float:
    """Measure OS Peak RSS for n=20,000 DMSC_GLS (fixed_k + unknown_k) in an isolated subprocess."""
    X20, _, k20 = make_scale_20k_cohort(seed=777)
    Xp20 = standardize_stage_p2(X20)
    _ = run_dmsc_gls(Xp20, k_regime="fixed_k", k_target=k20, seed=seed)
    _ = run_dmsc_gls(Xp20, k_regime="unknown_k", k_target=None, seed=seed)
    return _get_process_peak_rss_mb()


def _eval_dataset_task(task: tuple[str, str, int]) -> list[dict[str, Any]]:
    """Worker function evaluating all methods & regimes on one standard dataset."""
    suite, ds_id, seed = task
    X, y_true, meta = load_dataset(ds_id)
    n, p = X.shape
    k_true = int(meta["k_true"])
    rows: list[dict[str, Any]] = []

    for regime in ("fixed_k", "unknown_k"):
        k_arg = k_true if regime == "fixed_k" else None
        for method in METHODS:
            # Skip dense O(n^2)/O(n^3) baselines/ablations on n > 3000 unknown_k or n > 5000 fixed_k to avoid multi-minute OOM/hang
            if n > 3000 and method in ("DMS_EC", "RC_GLS", "DMSC_no_anchor") and regime == "unknown_k":
                rows.append({
                    "suite": suite,
                    "dataset": ds_id,
                    "is_core23": ds_id in CORE_23_COHORTS,
                    "n": n,
                    "p": p,
                    "k_true": k_true,
                    "regime": regime,
                    "method": method,
                    "status": "SKIPPED_DENSE_SCALE",
                    "k_est": np.nan,
                    "ari": np.nan,
                    "nmi": np.nan,
                    "runtime_sec": np.nan,
                    "batch_detected": np.nan,
                    "anchor_mode": False,
                    "gls_mode": "",
                    "auroc_outlier": np.nan,
                    "peak_mem_mb": np.nan,
                })
                continue
            out = _run_one_method(method, X, regime, k_arg, seed=seed)
            ari = float(adjusted_rand_score(y_true, out["labels"]))
            nmi = float(normalized_mutual_info_score(y_true, out["labels"]))
            rows.append({
                "suite": suite,
                "dataset": ds_id,
                "is_core23": ds_id in CORE_23_COHORTS,
                "n": n,
                "p": p,
                "k_true": k_true,
                "regime": regime,
                "method": method,
                "status": "SUCCESS",
                "k_est": int(out["k_est"]),
                "ari": round(ari, 4),
                "nmi": round(nmi, 4),
                "runtime_sec": round(float(out["runtime_sec"]), 3),
                "batch_detected": bool(out["batch_detected"]),
                "anchor_mode": bool(out["anchor_mode"]),
                "gls_mode": str(out["gls_mode"]),
                "auroc_outlier": np.nan,
                "peak_mem_mb": np.nan,
            })
    return rows


def _eval_batch_shift_task(task: tuple[str, int]) -> list[dict[str, Any]]:
    """Worker function evaluating 3-batch location-scale shifted cohort."""
    ds_id, seed = task
    X_raw, y_true, meta = load_dataset(ds_id)
    X_shifted = make_3batch_location_scale(X_raw, y_true, seed=123)
    n, p = X_shifted.shape
    k_true = int(meta["k_true"])
    rows: list[dict[str, Any]] = []

    for regime in ("fixed_k", "unknown_k"):
        k_arg = k_true if regime == "fixed_k" else None
        for method in METHODS:
            if n > 1500 and method == "DMSC_no_anchor":
                continue
            out = _run_one_method(method, X_shifted, regime, k_arg, seed=seed, standardize=True)
            ari = float(adjusted_rand_score(y_true, out["labels"]))
            nmi = float(normalized_mutual_info_score(y_true, out["labels"]))
            rows.append({
                "suite": "batch_3shift_cohort",
                "dataset": f"{ds_id}+3batch",
                "is_core23": ds_id in CORE_23_COHORTS,
                "n": n,
                "p": p,
                "k_true": k_true,
                "regime": regime,
                "method": method,
                "status": "SUCCESS",
                "k_est": int(out["k_est"]),
                "ari": round(ari, 4),
                "nmi": round(nmi, 4),
                "runtime_sec": round(float(out["runtime_sec"]), 3),
                "batch_detected": bool(out["batch_detected"]),
                "anchor_mode": bool(out["anchor_mode"]),
                "gls_mode": str(out["gls_mode"]),
                "auroc_outlier": np.nan,
                "peak_mem_mb": np.nan,
            })
    return rows


def run_ablation_suite(workers: int = 4, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    avail = list_datasets()
    all_rows: list[dict[str, Any]] = []

    small_tasks: list[tuple[str, str, int]] = []
    large_tasks: list[tuple[str, str, int]] = []
    for ds in avail["cohorts"]:
        _, _, meta = load_dataset(ds)
        t = ("cohort", ds, seed)
        if int(meta["n_samples"]) > 1500:
            large_tasks.append(t)
        else:
            small_tasks.append(t)
    for ds in avail["synthetic"]:
        suite = "synthetic_batch" if "batch" in ds else "synthetic"
        small_tasks.append((suite, ds, seed))

    print(f"Running {len(small_tasks)} standard datasets (workers={workers})...", flush=True)
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_eval_dataset_task, t): t for t in small_tasks}
            for fut in as_completed(futs):
                t = futs[fut]
                res_rows = fut.result()
                all_rows.extend(res_rows)
                dmsc_fix = [r for r in res_rows if r["method"] == "DMSC_GLS" and r["regime"] == "fixed_k"]
                if dmsc_fix:
                    r0 = dmsc_fix[0]
                    print(f"  [{r0['suite']:15s}] {r0['dataset']:24s} ARI={r0['ari']:.4f} ({r0['runtime_sec']:.2f}s)", flush=True)
    else:
        for t in small_tasks:
            res_rows = _eval_dataset_task(t)
            all_rows.extend(res_rows)

    print(f"Running {len(large_tasks)} large-n cohorts sequentially...", flush=True)
    for t in large_tasks:
        res_rows = _eval_dataset_task(t)
        all_rows.extend(res_rows)
        for r0 in [r for r in res_rows if r["method"] == "DMSC_GLS"]:
            print(f"  [{r0['regime']:9s}] {r0['dataset']:20s} ARI={r0['ari']:.4f} ({r0['runtime_sec']:.2f}s)", flush=True)

    # 3-batch location-scale stress suite across cohorts
    batch_small = [(ds, seed) for ds in BATCH_COHORT_TARGETS if ds != "digits_10c"]
    batch_large = [(ds, seed) for ds in BATCH_COHORT_TARGETS if ds == "digits_10c"]
    print(f"Running 3-batch location-scale stress suite ({len(BATCH_COHORT_TARGETS)} cohorts)...", flush=True)
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for res_rows in ex.map(_eval_batch_shift_task, batch_small):
                all_rows.extend(res_rows)
    else:
        for t in batch_small:
            all_rows.extend(_eval_batch_shift_task(t))
    for t in batch_large:
        all_rows.extend(_eval_batch_shift_task(t))

    # EXP-02b Outlier stress suite
    print("Running EXP-02b outlier stress suite...", flush=True)
    for name, X_exp, y_in, is_out, k_true in make_exp02b_outlier_suite(seed=99):
        n, p = X_exp.shape
        n_in = len(y_in)
        for method in ("RC_GLS", "DMSC_GLS", "DMSC_no_batch", "DMSC_no_gls", "DMSC_no_dms_views"):
            if n > 1500 and method == "RC_GLS":
                continue
            out = _run_one_method(method, X_exp, "fixed_k", k_true, seed=seed)
            auroc = float(roc_auc_score(is_out, out["anom_score"]))
            ari_in = float(adjusted_rand_score(y_in, out["labels"][:n_in]))
            all_rows.append({
                "suite": "outlier_exp02b",
                "dataset": name,
                "is_core23": False,
                "n": n,
                "p": p,
                "k_true": k_true,
                "regime": "fixed_k",
                "method": method,
                "status": "SUCCESS",
                "k_est": int(out["k_est"]),
                "ari": round(ari_in, 4),
                "nmi": np.nan,
                "runtime_sec": round(float(out["runtime_sec"]), 3),
                "batch_detected": bool(out["batch_detected"]),
                "anchor_mode": bool(out["anchor_mode"]),
                "gls_mode": str(out["gls_mode"]),
                "auroc_outlier": round(auroc, 5),
                "peak_mem_mb": np.nan,
            })
            print(f"  {name:16s} | {method:18s} | AUROC={auroc:.5f} | inlier_ARI={ari_in:.4f}", flush=True)

    # Large-n 20,000 scaling & memory gate
    print("Running n=20,000 scaling & memory benchmark...", flush=True)
    X20, y20, k20 = make_scale_20k_cohort(seed=777)
    Xp20 = standardize_stage_p2(X20)
    for regime in ("fixed_k", "unknown_k"):
        k_arg = k20 if regime == "fixed_k" else None
        for method in ("DMSC_GLS", "DMSC_no_batch", "DMSC_no_gls", "DMSC_no_dms_views"):
            out = _run_one_method(method, Xp20, regime, k_arg, seed=seed, standardize=False)
            rss_mb = _get_process_peak_rss_mb()
            ari20 = float(adjusted_rand_score(y20, out["labels"]))
            nmi20 = float(normalized_mutual_info_score(y20, out["labels"]))
            all_rows.append({
                "suite": "scale_20k",
                "dataset": "synth_scale_20k",
                "is_core23": False,
                "n": Xp20.shape[0],
                "p": Xp20.shape[1],
                "k_true": k20,
                "regime": regime,
                "method": method,
                "status": "SUCCESS",
                "k_est": int(out["k_est"]),
                "ari": round(ari20, 4),
                "nmi": round(nmi20, 4),
                "runtime_sec": round(float(out["runtime_sec"]), 3),
                "batch_detected": bool(out["batch_detected"]),
                "anchor_mode": bool(out["anchor_mode"]),
                "gls_mode": str(out["gls_mode"]),
                "auroc_outlier": np.nan,
                "peak_mem_mb": round(rss_mb, 1),
            })
            print(f"  synth_20k ({regime:9s}) | {method:18s} | ARI={ari20:.4f} | K={out['k_est']}/{k20} | {out['runtime_sec']:.2f}s | PeakRSS={rss_mb:.1f}MB", flush=True)

        # Record skipped O(n^2)/O(n^3) dense baselines on n=20,000
        for skip_m in ("DMS_EC", "RC_GLS", "DMSC_no_anchor"):
            all_rows.append({
                "suite": "scale_20k",
                "dataset": "synth_scale_20k",
                "is_core23": False,
                "n": Xp20.shape[0],
                "p": Xp20.shape[1],
                "k_true": k20,
                "regime": regime,
                "method": skip_m,
                "status": "SKIPPED_OOM_RISK",
                "k_est": np.nan,
                "ari": np.nan,
                "nmi": np.nan,
                "runtime_sec": np.nan,
                "batch_detected": np.nan,
                "anchor_mode": False,
                "gls_mode": "",
                "auroc_outlier": np.nan,
                "peak_mem_mb": np.nan,
            })

    # Isolated subprocess OS Peak RSS & tracemalloc measurement on n=20,000 DMSC_GLS
    with ProcessPoolExecutor(max_workers=1) as ex_mem:
        isolated_rss_mb = float(ex_mem.submit(_isolated_20k_rss_worker, seed).result())

    tracemalloc.start()
    _ = run_dmsc_gls(Xp20, k_regime="fixed_k", k_target=k20, seed=seed)
    _, peak_traced = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_traced_mb = peak_traced / (1024.0 * 1024.0)

    df = pd.DataFrame(all_rows)
    df.loc[df["suite"] == "scale_20k", "peak_mem_mb"] = round(isolated_rss_mb, 1)
    summary_rows = []
    for method in METHODS:
        sub = df[(df["method"] == method) & (df["status"] == "SUCCESS")]
        c23_fix = sub[(sub["suite"] == "cohort") & (sub["is_core23"]) & (sub["regime"] == "fixed_k")]
        c_all_fix = sub[(sub["suite"] == "cohort") & (sub["regime"] == "fixed_k")]
        c_all_unk = sub[(sub["suite"] == "cohort") & (sub["regime"] == "unknown_k")]
        syn_clean_fix = sub[(sub["suite"] == "synthetic") & (sub["regime"] == "fixed_k")]
        batch_all_fix = sub[sub["suite"].isin(["synthetic_batch", "batch_3shift_cohort"]) & (sub["regime"] == "fixed_k")]
        out_df = sub[sub["suite"] == "outlier_exp02b"]
        n_le_1000 = sub[(sub["suite"] == "cohort") & (sub["n"] <= 1000) & (sub["regime"] == "fixed_k")]
        thy_fix = sub[(sub["dataset"] == "thyroid_ann") & (sub["regime"] == "fixed_k")]
        s20_fix = sub[(sub["dataset"] == "synth_scale_20k") & (sub["regime"] == "fixed_k")]

        summary_rows.append({
            "method": method,
            "core23_median_ari_fixed": round(float(c23_fix["ari"].median()), 4) if len(c23_fix) else np.nan,
            "all_cohorts_median_ari_fixed": round(float(c_all_fix["ari"].median()), 4) if len(c_all_fix) else np.nan,
            "all_cohorts_median_ari_unk": round(float(c_all_unk["ari"].median()), 4) if len(c_all_unk) else np.nan,
            "synth_clean_median_ari": round(float(syn_clean_fix["ari"].median()), 4) if len(syn_clean_fix) else np.nan,
            "batch_stress_mean_ari": round(float(batch_all_fix["ari"].mean()), 4) if len(batch_all_fix) else np.nan,
            "batch_stress_median_ari": round(float(batch_all_fix["ari"].median()), 4) if len(batch_all_fix) else np.nan,
            "exp02b_min_auroc": round(float(out_df["auroc_outlier"].min()), 5) if len(out_df) else np.nan,
            "n_le_1000_total_sec": round(float(n_le_1000["runtime_sec"].sum()), 2) if len(n_le_1000) else np.nan,
            "thyroid_ann_ari_fixed": round(float(thy_fix["ari"].iloc[0]), 4) if len(thy_fix) else np.nan,
            "thyroid_ann_sec_fixed": round(float(thy_fix["runtime_sec"].iloc[0]), 2) if len(thy_fix) else np.nan,
            "scale20k_sec_fixed": round(float(s20_fix["runtime_sec"].iloc[0]), 2) if len(s20_fix) else np.nan,
        })

    sum_df = pd.DataFrame(summary_rows)
    meta_info = {
        "peak_traced_20k_mb": round(peak_traced_mb, 1),
        "peak_rss_mb": round(isolated_rss_mb, 1),
        "n_cohorts": len(avail["cohorts"]),
        "n_synthetic": len(avail["synthetic"]),
    }
    return df, sum_df, meta_info


def write_markdown_report(df: pd.DataFrame, sum_df: pd.DataFrame, meta: dict[str, Any], out_path: Path) -> None:
    """Write human-readable ablation & acceptance gate verification report."""
    dmsc = sum_df[sum_df["method"] == "DMSC_GLS"].iloc[0]
    dms = sum_df[sum_df["method"] == "DMS_EC"].iloc[0]
    rc = sum_df[sum_df["method"] == "RC_GLS"].iloc[0]
    no_bat = sum_df[sum_df["method"] == "DMSC_no_batch"].iloc[0]

    thy_df = df[(df["dataset"] == "thyroid_ann") & (df["method"] == "DMSC_GLS")]
    s20_df = df[(df["dataset"] == "synth_scale_20k") & (df["method"] == "DMSC_GLS")]
    thy_max_t = float(thy_df["runtime_sec"].max())
    s20_max_t = float(s20_df["runtime_sec"].max())

    gates = [
        ("thyroid_ann fixed & unknown_k < 15s", thy_max_t < 15.0, f"{thy_max_t:.2f}s"),
        ("synth_20k fixed & unknown_k < 15s", s20_max_t < 15.0, f"{s20_max_t:.2f}s"),
        ("synth_20k peak RAM < 2.0 GB", meta["peak_traced_20k_mb"] < 2048.0 and meta["peak_rss_mb"] < 2048.0, f"traced={meta['peak_traced_20k_mb']:.1f}MB, RSS={meta['peak_rss_mb']:.1f}MB"),
        ("thyroid_ann ARI >= RC_GLS", float(dmsc["thyroid_ann_ari_fixed"]) >= float(rc["thyroid_ann_ari_fixed"]), f"DMSC={dmsc['thyroid_ann_ari_fixed']:.4f} vs RC={rc['thyroid_ann_ari_fixed']:.4f}"),
        ("Batch stress mean ARI beats DMS_EC & RC_GLS", float(dmsc["batch_stress_mean_ari"]) > max(float(dms["batch_stress_mean_ari"]), float(rc["batch_stress_mean_ari"])), f"DMSC={dmsc['batch_stress_mean_ari']:.4f} vs DMS={dms['batch_stress_mean_ari']:.4f}, RC={rc['batch_stress_mean_ari']:.4f}"),
        ("Clean cohort median ARI preserved (<= 0.01 drop vs no_batch)", float(dmsc["core23_median_ari_fixed"]) >= float(no_bat["core23_median_ari_fixed"]) - 0.01, f"DMSC={dmsc['core23_median_ari_fixed']:.4f} vs no_batch={no_bat['core23_median_ari_fixed']:.4f}"),
        ("EXP-02b outlier AUROC >= 0.99", float(dmsc["exp02b_min_auroc"]) >= 0.99, f"min AUROC={dmsc['exp02b_min_auroc']:.5f}"),
    ]

    lines = [
        "# DMSC_GLS Full Ablation & Scaling Verification Report",
        "",
        f"- Real cohorts evaluated: **{meta['n_cohorts']}** (including all 23 core cohorts)",
        f"- Synthetic datasets evaluated: **{meta['n_synthetic']}** + 8 three-batch shifted cohorts + 3 EXP-02b outlier suites + n=20,000 scaling suite",
        f"- Peak memory (n=20,000): **{meta['peak_traced_20k_mb']:.1f} MB** traced / **{meta['peak_rss_mb']:.1f} MB** OS Peak RSS",
        "",
        "## Quantitative Acceptance Gates",
        "",
        "| Gate | Status | Observed |",
        "| :--- | :---: | :--- |",
    ]
    for g_name, ok, obs in gates:
        lines.append(f"| {g_name} | {'PASS' if ok else 'FAIL'} | {obs} |")

    lines.extend([
        "",
        "## Pareto Ablation Summary",
        "",
        sum_df.to_markdown(index=False),
        "",
        "## Batch Stress Suite Breakdown (fixed_k)",
        "",
        df[df["suite"].isin(["synthetic_batch", "batch_3shift_cohort"]) & (df["regime"] == "fixed_k") & (df["method"].isin(["DMS_EC", "RC_GLS", "DMSC_GLS", "DMSC_no_batch"]))][
            ["dataset", "method", "ari", "batch_detected", "runtime_sec"]
        ].pivot(index="dataset", columns="method", values="ari").to_markdown(),
        "",
        "## Large-n Scaling Results",
        "",
        df[df["dataset"].isin(["digits_10c", "thyroid_ann", "synth_scale_20k"]) & (df["status"] == "SUCCESS")][
            ["dataset", "n", "regime", "method", "k_est", "k_true", "ari", "runtime_sec", "anchor_mode", "peak_mem_mb"]
        ].to_markdown(index=False),
        "",
    ])
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full DMSC_GLS ablation and benchmark suite.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    df, sum_df, meta = run_ablation_suite(workers=args.workers, seed=args.seed)

    bench_csv = out_dir / "ablation_benchmarks.csv"
    sum_csv = out_dir / "ablation_summary.csv"
    rep_md = out_dir / "ablation_report.md"

    df.to_csv(bench_csv, index=False)
    sum_df.to_csv(sum_csv, index=False)
    write_markdown_report(df, sum_df, meta, rep_md)

    print("\n=== PARETO SUMMARY ===", flush=True)
    print(sum_df.to_string(index=False), flush=True)
    print(f"\nSaved:\n  {bench_csv}\n  {sum_csv}\n  {rep_md}", flush=True)


if __name__ == "__main__":
    main()
