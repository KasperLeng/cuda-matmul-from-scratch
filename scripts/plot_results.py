#!/usr/bin/env python3
"""Draws the two charts in the README from results/benchmark.csv.

    python scripts/plot_results.py

results/speedup.png         GFLOPS of each step at the largest size, vs cuBLAS
results/gflops_vs_size.png  GFLOPS of each kernel across matrix sizes
"""

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter  # noqa: E402

import sgemm  # noqa: E402  (kernel names only)

# Colors: one categorical slot per kernel, in a fixed order; cuBLAS is the
# neutral reference.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
OURS = "#257de0"
BASELINE_COLOR = "#666666"
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 10,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK_2,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.facecolor": "white",
})


def load(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("M", "N", "K"):
            r[k] = int(r[k])
        for k in ("gflops", "ms_median", "pct_of_cublas", "speedup_vs_naive"):
            r[k] = float(r[k]) if r.get(k) not in (None, "") else None
    return rows


def speedup_chart(rows, size, gpu, out):
    data = {r["kernel"]: r for r in rows if r["M"] == size}
    kernels = [k for k in sgemm.ORDER if k in data]
    values = [data[k]["gflops"] for k in kernels]
    colors = [BASELINE_COLOR if k == sgemm.BASELINE else OURS for k in kernels]

    fig, ax = plt.subplots(figsize=(9, 0.55 * len(kernels) + 1.3), dpi=150)
    y = list(range(len(kernels)))[::-1]  # first step at the top
    ax.barh(y, values, height=0.62, color=colors, edgecolor="white", linewidth=2)

    xmax = max(values)
    for yi, k, v in zip(y, kernels, values):
        r = data[k]
        parts = [f"{v:,.0f} GFLOPS"]
        if k != "naive" and r["speedup_vs_naive"]:
            parts.append(f"{r['speedup_vs_naive']:.1f}× naive")
        if k != sgemm.BASELINE and r["pct_of_cublas"]:
            parts.append(f"{r['pct_of_cublas']:.0f}% of cuBLAS")
        ax.text(v + xmax * 0.01, yi, "  ·  ".join(parts), va="center", ha="left", color=INK, fontsize=9)

    ax.set_yticks(y)
    ax.set_yticklabels([sgemm.LABELS[k] for k in kernels], color=INK)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, xmax * 1.45)  # room for the labels
    ax.set_xlabel("GFLOPS (higher is better)")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.set_title(f"SGEMM, {size}×{size}×{size} FP32 on {gpu}", loc="left", color=INK, fontsize=12, pad=12)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def size_chart(rows, gpu, out):
    sizes = sorted({r["M"] for r in rows})
    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    for i, k in enumerate(sgemm.ORDER):
        pts = sorted((r["M"], r["gflops"]) for r in rows if r["kernel"] == k)
        if not pts:
            continue
        xs, ys = zip(*pts)
        if k == sgemm.BASELINE:
            ax.plot(xs, ys, color=BASELINE_COLOR, linewidth=2, linestyle="--", marker="o", markersize=5,
                    label=sgemm.LABELS[k], zorder=3)
        else:
            ax.plot(xs, ys, color=SERIES[i % len(SERIES)], linewidth=2, marker="o", markersize=5,
                    markeredgecolor="white", markeredgewidth=1, label=sgemm.LABELS[k], zorder=3)
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator(sizes))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}"))
    ax.xaxis.set_minor_locator(FixedLocator([]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xlabel("Matrix size (M = N = K)")
    ax.set_ylabel("GFLOPS")
    ax.set_ylim(bottom=0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left", labelcolor=INK)
    ax.set_title(f"Throughput vs matrix size on {gpu}", loc="left", color=INK, fontsize=12, pad=12)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", type=Path, default=ROOT / "results" / "benchmark.csv")
    p.add_argument("--size", type=int, default=None, help="size for the bar chart (default: largest)")
    args = p.parse_args()

    if not args.csv.exists():
        sys.exit(f"{args.csv} not found. Run bench/benchmark.py first.")
    rows = load(args.csv)
    size = args.size or max(r["M"] for r in rows)
    gpu = rows[0]["gpu"]
    info = args.csv.parent / "gpu_info.json"
    if info.exists():
        gpu = json.loads(info.read_text()).get("name", gpu)

    out_dir = args.csv.parent
    speedup_chart(rows, size, gpu, out_dir / "speedup.png")
    size_chart(rows, gpu, out_dir / "gflops_vs_size.png")
    print(f"Wrote {out_dir / 'speedup.png'} and {out_dir / 'gflops_vs_size.png'}")


if __name__ == "__main__":
    main()
