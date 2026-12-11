"""5-way benchmark comparing DualLap-EC, ConforGLS, SR-ABGC, MultiView-SVD, and RMT-GLS."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Literal

import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.loader import list_datasets, load_dataset
from src.runner import MethodName, run_method

Regime = Literal["fixed_k", "unknown_k"]

METHODS: tuple[MethodName, ...] = (
    "DualLap-EC",
    "ConforGLS",
    "SR-ABGC",
    "MultiView-SVD",
    "RMT-GLS",
)
DENSE_O_N2_METHODS: tuple[MethodName, ...] = ("DualLap-EC", "ConforGLS")
DEFAULT_DATASETS: list[str] = [
    "leukemia_golub",
    "wine",
    "breast_cancer_wdbc",
    "mice_protein",
    "synth_v3_heavytail",
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for the benchmark suite."""
    parser = argparse.ArgumentParser(
        description="Benchmark DualLap-EC, ConforGLS, SR-ABGC, MultiView-SVD, and RMT-GLS."
    )
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=None,
        help="Dataset IDs (or 'all' for all cohorts and synthetic datasets).",
    )
    parser.add_argument("--regime", choices=["fixed_k", "unknown_k"], default="fixed_k")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--max-n-dense",
        type=int,
        default=4000,
        help="Skip O(N^2) dense methods (DualLap-EC, ConforGLS) when N exceeds this threshold.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing --out CSV, skipping datasets already present.",
    )
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "benchmark_comparison.csv")
    return parser.parse_args(argv)


def resolve_datasets(requested: list[str] | None) -> list[str]:
    """Resolve requested dataset IDs, 'all', or default benchmark datasets."""
    if requested == ["all"]:
        avail = list_datasets()
        return avail["cohorts"] + avail["synthetic"]
    if requested:
        return list(requested)
    return list(DEFAULT_DATASETS)


def run_benchmark(
    datasets: list[str],
    regime: Regime,
    seed: int,
    *,
    max_n_dense: int = 4000,
    out_path: Path | None = None,
    resume: bool = False,
) -> pd.DataFrame:
    """Run all five clustering methods across datasets and collect metrics."""
    rows: list[dict[str, object]] = []
    done_datasets: set[str] = set()
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if resume and out_path.exists():
            # Skip only datasets that already completed all 5 methods in the existing CSV
            existing = pd.read_csv(out_path)
            rows = existing.to_dict(orient="records")
            counts = existing.groupby("dataset")["method"].nunique()
            done_datasets = set(counts[counts >= len(METHODS)].index)
            if done_datasets:
                print(f"Resuming: skipping {len(done_datasets)} completed datasets.", flush=True)
    for ds in datasets:
        if ds in done_datasets:
            continue
        X, y_true, meta = load_dataset(ds)
        n_samples = X.shape[0]
        k_arg: int | None = int(meta["k_true"]) if regime == "fixed_k" else None
        for method in METHODS:
            # Guard against O(N^2) memory/runtime blowup on large cohorts for dense affinity methods
            if method in DENSE_O_N2_METHODS and n_samples > max_n_dense:
                rows.append(
                    {
                        "dataset": ds,
                        "n": n_samples,
                        "p": X.shape[1],
                        "k_true": meta["k_true"],
                        "regime": regime,
                        "method": method,
                        "k_est": None,
                        "ari": None,
                        "nmi": None,
                        "runtime_sec": None,
                        "is_null_like": None,
                        "status": f"SKIPPED_LARGE_N(N={n_samples}>{max_n_dense})",
                    }
                )
                print(
                    f"{ds:20s} | {method:12s} | SKIPPED (N={n_samples} > max_n_dense={max_n_dense})",
                    flush=True,
                )
                continue
            res = run_method(method, X, n_clusters=k_arg, seed=seed)
            ari_val = float(adjusted_rand_score(y_true, res.labels))
            nmi_val = float(normalized_mutual_info_score(y_true, res.labels))
            rows.append(
                {
                    "dataset": ds,
                    "n": n_samples,
                    "p": X.shape[1],
                    "k_true": meta["k_true"],
                    "regime": regime,
                    "method": method,
                    "k_est": res.k_estimated,
                    "ari": round(ari_val, 4),
                    "nmi": round(nmi_val, 4),
                    "runtime_sec": round(res.runtime_sec, 3),
                    "is_null_like": res.is_null_like,
                    "status": "OK",
                }
            )
            print(
                f"{ds:20s} | {method:12s} | K={res.k_estimated}/{meta['k_true']} "
                f"| ARI={ari_val:.4f} | NMI={nmi_val:.4f} | {res.runtime_sec:.2f}s",
                flush=True,
            )
        if out_path is not None:
            pd.DataFrame(rows).to_csv(out_path, index=False)
    return pd.DataFrame(rows)


def print_summary_table(df: pd.DataFrame) -> None:
    """Print per-method mean ARI, mean NMI, and mean runtime summary table."""
    if df.empty:
        return
    df_ok = df[df["status"] == "OK"] if "status" in df.columns else df
    if df_ok.empty:
        return
    summary = (
        df_ok.groupby("method", sort=False)[["ari", "nmi", "runtime_sec"]]
        .mean()
        .reindex([m for m in METHODS if m in df_ok["method"].values])
    )
    counts = df_ok.groupby("method", sort=False)["dataset"].count()
    print("\n=== Summary (Mean across completed datasets) ===")
    print(f"{'Method':12s} | {'Count':>5s} | {'Mean ARI':>8s} | {'Mean NMI':>8s} | {'Mean Runtime (s)':>16s}")
    print("-" * 61)
    for method, row in summary.iterrows():
        n_done = int(counts.get(method, 0))
        print(
            f"{str(method):12s} | {n_done:5d} | {row['ari']:8.4f} | {row['nmi']:8.4f} | {row['runtime_sec']:16.3f}"
        )


def main() -> None:
    """Execute benchmark suite, save CSV results, and print summary table."""
    args = parse_args()
    ds_list = resolve_datasets(args.datasets)
    df = run_benchmark(
        ds_list,
        regime=args.regime,
        seed=args.seed,
        max_n_dense=args.max_n_dense,
        out_path=args.out,
        resume=args.resume,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print_summary_table(df)
    print(f"\nSaved results to {args.out}")


if __name__ == "__main__":
    main()
