"""4-way benchmark comparing SpecDual, ConforGLS, ParesClust, and AdaptiveSpec."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.loader import list_datasets, load_dataset
from src.runner import run_method


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark SpecDual, ConforGLS, ParesClust, and AdaptiveSpec.")
    parser.add_argument("--datasets", nargs="*", default=None, help="Dataset IDs (or 'all' for all cohorts).")
    parser.add_argument("--regime", choices=["fixed_k", "unknown_k"], default="fixed_k")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "benchmark_comparison.csv")
    args = parser.parse_args()

    avail = list_datasets()
    if args.datasets == ["all"]:
        ds_list = avail["cohorts"] + avail["synthetic"]
    elif args.datasets:
        ds_list = args.datasets
    else:
        ds_list = [
            "leukemia_golub",
            "wine",
            "breast_cancer_wdbc",
            "mice_protein",
            "synth_v3_heavytail",
        ]

    rows = []
    for ds in ds_list:
        X, y_true, meta = load_dataset(ds)
        k_arg = meta["k_true"] if args.regime == "fixed_k" else None
        for method in ("SpecDual", "ConforGLS", "ParesClust", "PrismNACC", "AdaptiveSpec"):
            res = run_method(method, X, n_clusters=k_arg, seed=args.seed)
            ari_val = float(adjusted_rand_score(y_true, res.labels))
            nmi_val = float(normalized_mutual_info_score(y_true, res.labels))
            rows.append({
                "dataset": ds,
                "n": X.shape[0],
                "p": X.shape[1],
                "k_true": meta["k_true"],
                "regime": args.regime,
                "method": method,
                "k_est": res.k_estimated,
                "ari": round(ari_val, 4),
                "nmi": round(nmi_val, 4),
                "runtime_sec": round(res.runtime_sec, 3),
                "is_null_like": res.is_null_like,
            })
            print(f"{ds:20s} | {method:10s} | K={res.k_estimated}/{meta['k_true']} | ARI={ari_val:.4f} | NMI={nmi_val:.4f} | {res.runtime_sec:.2f}s")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"\nSaved results to {args.out}")


if __name__ == "__main__":
    main()
