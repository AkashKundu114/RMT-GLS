"""Generate print-ready vector PDF figures from the 60-dataset benchmark CSVs."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT_DIR = ROOT / "paper_figures"

plt.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

METHODS = ["RMT-GLS", "ConforGLS", "MultiView-SVD", "DualLap-EC", "SR-ABGC"]
COLORS = {
    "RMT-GLS": "#1B6B4F",
    "ConforGLS": "#2B5B84",
    "MultiView-SVD": "#D97706",
    "DualLap-EC": "#6D28D9",
    "SR-ABGC": "#64748B",
}


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load completed rows from fixed_k and unknown_k 60-dataset CSVs."""
    df_fix = pd.read_csv(RESULTS / "benchmark_all_60.csv")
    df_unk = pd.read_csv(RESULTS / "benchmark_all_60_unknown_k.csv")
    return df_fix[df_fix["status"] == "OK"].copy(), df_unk[df_unk["status"] == "OK"].copy()


def plot_common55(df_fix: pd.DataFrame, df_unk: pd.DataFrame) -> None:
    """Figure 1: Paired Common-55 (N <= 4,000) ARI & NMI comparison."""
    c55_f = df_fix[df_fix["n"] <= 4000].groupby("method")[["ari", "nmi"]].mean()
    c55_u = df_unk[df_unk["n"] <= 4000].groupby("method")[["ari", "nmi"]].mean()

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.2), sharey=True)
    x = np.arange(len(METHODS))
    w = 0.36

    for ax, tbl, title in [
        (axes[0], c55_f, "(a) Known-K (fixed_k, N <= 4,000)"),
        (axes[1], c55_u, "(b) Estimated-K (unknown_k, N <= 4,000)"),
    ]:
        aris = [tbl.loc[m, "ari"] for m in METHODS]
        nmis = [tbl.loc[m, "nmi"] for m in METHODS]
        b1 = ax.bar(x - w / 2, aris, width=w, label="Mean ARI", color="#1B6B4F", alpha=0.92)
        b2 = ax.bar(x + w / 2, nmis, width=w, label="Mean NMI", color="#2B5B84", alpha=0.85)
        for rect in (*b1, *b2):
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=7.2)
        ax.set_xticks(x)
        ax.set_xticklabels(METHODS, rotation=18, ha="right")
        ax.set_ylim(0, 0.65)
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    axes[0].set_ylabel("Score (Common 55 Datasets)")
    axes[1].legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig1_common55_comparison.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_pareto(df_fix: pd.DataFrame, df_unk: pd.DataFrame) -> None:
    """Figure 2: Runtime vs Mean ARI Pareto frontier."""
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.1), sharey=True)
    for ax, df, title in [
        (axes[0], df_fix, "(a) fixed_k (All Completed)"),
        (axes[1], df_unk, "(b) unknown_k (All Completed)"),
    ]:
        grp = df.groupby("method")[["ari", "runtime_sec"]].mean()
        for m in METHODS:
            rt, ari = grp.loc[m, "runtime_sec"], grp.loc[m, "ari"]
            marker = "*" if m == "RMT-GLS" else "o"
            size = 180 if m == "RMT-GLS" else 75
            ax.scatter(rt, ari, s=size, color=COLORS[m], marker=marker, zorder=4, edgecolors="black", linewidths=0.6)
            dx = 0.08 * rt
            dy = 0.008 if m != "MultiView-SVD" else -0.018
            ax.annotate(m, (rt + dx, ari + dy), fontsize=8.0, fontweight="bold" if m == "RMT-GLS" else "normal")
        ax.set_xscale("log")
        ax.set_xlim(1.0, 14.0)
        ax.set_ylim(0.30, 0.56)
        ax.set_xlabel("Mean Runtime per Dataset (s, log scale)")
        ax.set_title(title, fontweight="bold")
        ax.grid(True, which="both", linestyle="--", alpha=0.3)

    axes[0].set_ylabel("Mean ARI")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig2_pareto_runtime_vs_ari.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_large_and_batch(df_fix: pd.DataFrame) -> None:
    """Figure 3: Large-N (N > 4,000) scaling and batch-deconfounding stress suites."""
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.2))

    # Panel (a): Large-N cohorts
    large_ds = ["dry_bean", "har", "cifar10", "covertype", "unsw_nb15"]
    large_lbl = ["dry_bean\n(13.6K)", "har\n(10.3K)", "cifar10\n(60K)", "covertype\n(581K)", "unsw_nb15\n(2.28M)"]
    lg = df_fix[df_fix["dataset"].isin(large_ds)].pivot(index="dataset", columns="method", values="ari").reindex(large_ds)
    x = np.arange(len(large_ds))
    w = 0.25
    for idx, m in enumerate(["RMT-GLS", "MultiView-SVD", "SR-ABGC"]):
        vals = lg[m].values
        axes[0].bar(x + (idx - 1) * w, vals, width=w, label=m, color=COLORS[m], alpha=0.9)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(large_lbl, fontsize=7.8)
    axes[0].set_ylabel("ARI (fixed_k)")
    axes[0].set_ylim(0, 1.0)
    axes[0].set_title("(a) Large-Scale O(N) Cohorts (N > 4,000)", fontweight="bold")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(frameon=False, fontsize=7.8, loc="upper right")

    # Panel (b): Batch-shifted stress cohorts
    batch_ds = ["synth_batch_shift", "synth_multifactor_batch", "synth_block_batch", "synth_nonlinear_batch"]
    batch_lbl = ["batch_shift", "multifactor", "block_batch", "nonlinear"]
    bt = df_fix[df_fix["dataset"].isin(batch_ds)].pivot(index="dataset", columns="method", values="ari").reindex(batch_ds)
    xb = np.arange(len(batch_ds))
    wb = 0.16
    for idx, m in enumerate(METHODS):
        axes[1].bar(xb + (idx - 2) * wb, bt[m].values, width=wb, label=m, color=COLORS[m], alpha=0.9)
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels(batch_lbl, rotation=15, ha="right", fontsize=8.0)
    axes[1].set_ylabel("ARI (fixed_k)")
    axes[1].set_ylim(0, 1.12)
    axes[1].set_title("(b) Batch-Shift Stress Suites", fontweight="bold")
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].legend(frameon=False, fontsize=7.2, ncol=2, loc="upper left")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig3_large_scale_and_batch.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df_fix, df_unk = load_data()
    plot_common55(df_fix, df_unk)
    plot_pareto(df_fix, df_unk)
    plot_large_and_batch(df_fix)
    print("Generated PDF figures in", OUT_DIR)


if __name__ == "__main__":
    main()
