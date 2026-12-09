"""5-way benchmark comparing SpecDual, ConforGLS, ParesClust, PrismNACC, and AdaptiveSpec."""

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
    "SpecDual",
    "ConforGLS",
    "ParesClust",
    "PrismNACC",
    "AdaptiveSpec",
)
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
        description="Benchmark SpecDual, ConforGLS, ParesClust, PrismNACC, and AdaptiveSpec."
    )
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=None,
        help="Dataset IDs (or 'all' for all cohorts and synthetic datasets).",
    )
    parser.add_argument("--regime", choices=["fixed_k", "unknown_k"], default="fixed_k")
    parser.add_argument("--seed", type=int, default=42)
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


def run_benchmark(datasets: list[str], regime: Regime, seed: int) -> pd.DataFrame:
    """Run all five clustering methods across datasets and collect metrics."""
    rows: list[dict[str, object]] = []
    for ds in datasets:
        X, y_true, meta = load_dataset(ds)
        k_arg: int | None = int(meta["k_true"]) if regime == "fixed_k" else None
        for method in METHODS:
            res = run_method(method, X, n_clusters=k_arg, seed=seed)
            ari_val = float(adjusted_rand_score(y_true, res.labels))
            nmi_val = float(normalized_mutual_info_score(y_true, res.labels))
            rows.append(
                {
                    "dataset": ds,
                    "n": X.shape[0],
                    "p": X.shape[1],
                    "k_true": meta["k_true"],
                    "regime": regime,
                    "method": method,
                    "k_est": res.k_estimated,
                    "ari": round(ari_val, 4),
                    "nmi": round(nmi_val, 4),
                    "runtime_sec": round(res.runtime_sec, 3),
                    "is_null_like": res.is_null_like,
                }
            )
            print(
                f"{ds:20s} | {method:12s} | K={res.k_estimated}/{meta['k_true']} "
                f"| ARI={ari_val:.4f} | NMI={nmi_val:.4f} | {res.runtime_sec:.2f}s"
            )
    return pd.DataFrame(rows)


def print_summary_table(df: pd.DataFrame) -> None:
    """Print per-method mean ARI, mean NMI, and mean runtime summary table."""
    if df.empty:
        return
    summary = (
        df.groupby("method", sort=False)[["ari", "nmi", "runtime_sec"]]
        .mean()
        .reindex([m for m in METHODS if m in df["method"].values])
    )
    print("\n=== Summary (Mean across datasets) ===")
    print(f"{'Method':12s} | {'Mean ARI':>8s} | {'Mean NMI':>8s} | {'Mean Runtime (s)':>16s}")
    print("-" * 53)
    for method, row in summary.iterrows():
        print(
            f"{str(method):12s} | {row['ari']:8.4f} | {row['nmi']:8.4f} | {row['runtime_sec']:16.3f}"
        )


def main() -> None:
    """Execute benchmark suite, save CSV results, and print summary table."""
    args = parse_args()
    ds_list = resolve_datasets(args.datasets)
    df = run_benchmark(ds_list, regime=args.regime, seed=args.seed)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print_summary_table(df)
    print(f"\nSaved results to {args.out}")


if __name__ == "__main__":
    main()
