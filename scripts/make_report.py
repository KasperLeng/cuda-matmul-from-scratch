#!/usr/bin/env python3
"""Writes your measured results into README.md.

    python scripts/make_report.py

Replaces everything between <!-- RESULTS:START --> and <!-- RESULTS:END -->
with: the GPU, a headline sentence, the two charts, a GFLOPS table and (if
you ran profiling) the Nsight Compute summary table. Nothing outside the
markers is touched. Re-run it whenever you re-benchmark.
"""

import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import sgemm  # noqa: E402  (kernel names only)

README = ROOT / "README.md"
RESULTS = ROOT / "results"
START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"


def load_benchmark():
    path = RESULTS / "benchmark.csv"
    if not path.exists():
        sys.exit(f"{path} not found. Run bench/benchmark.py first.")
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["M"] = int(r["M"])
        r["gflops"] = float(r["gflops"])
        r["pct_of_cublas"] = float(r["pct_of_cublas"]) if r["pct_of_cublas"] else None
        r["speedup_vs_naive"] = float(r["speedup_vs_naive"]) if r["speedup_vs_naive"] else None
    return rows


def build_section(rows):
    info_path = RESULTS / "gpu_info.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else {"name": rows[0]["gpu"]}
    sizes = sorted({r["M"] for r in rows})
    top = max(sizes)
    at_top = {r["kernel"]: r for r in rows if r["M"] == top}

    out = []
    gpu_line = f"GPU: **{info['name']}**"
    if "compute_capability" in info:
        gpu_line += (f" (compute capability {info['compute_capability']}, {info['sm_count']} SMs), "
                     f"PyTorch {info['torch']}, CUDA {info['cuda']}")
    out.append(gpu_line + ".")
    out.append("")

    ours = [k for k in sgemm.KERNELS if k in at_top]
    if ours:
        best = max(ours, key=lambda k: at_top[k]["gflops"])
        b = at_top[best]
        sentence = f"At {top}×{top}×{top}, the fastest kernel ({sgemm.LABELS[best]}) runs at **{b['gflops']:,.0f} GFLOPS**"
        if b["pct_of_cublas"]:
            sentence += f", **{b['pct_of_cublas']:.0f}% of cuBLAS**"
        if b["speedup_vs_naive"]:
            sentence += f", and **{b['speedup_vs_naive']:.0f}× faster than the naive kernel**"
        out.append(sentence + ".")
        out.append("")

    out.append("![GFLOPS at each optimization step](results/speedup.png)")
    out.append("")
    out.append("![GFLOPS vs matrix size](results/gflops_vs_size.png)")
    out.append("")

    header = "| Kernel | " + " | ".join(f"{n}³" for n in sizes) + f" | % of cuBLAS at {top}³ |"
    out.append("GFLOPS (median of 5 timed batches):")
    out.append("")
    out.append(header)
    out.append("|---" * (len(sizes) + 2) + "|")
    for k in sgemm.ORDER:
        cells = []
        for n in sizes:
            r = next((r for r in rows if r["kernel"] == k and r["M"] == n), None)
            cells.append(f"{r['gflops']:,.0f}" if r else "-")
        pct = at_top.get(k, {}).get("pct_of_cublas")
        out.append(f"| {sgemm.LABELS[k]} | " + " | ".join(cells) + f" | {pct:.0f}% |" if pct else
                   f"| {sgemm.LABELS[k]} | " + " | ".join(cells) + " | - |")
    out.append("")

    ncu_md = RESULTS / "ncu_summary.md"
    if ncu_md.exists():
        ncu_csv = RESULTS / "ncu_summary.csv"
        sizes_profiled = set()
        if ncu_csv.exists():
            with open(ncu_csv) as f:
                sizes_profiled = {r["size"] for r in csv.DictReader(f)}
        where = f" at {next(iter(sizes_profiled))}³" if len(sizes_profiled) == 1 else ""
        out.append(f"Nsight Compute, one launch per kernel{where} (`--set full`; ncu locks clocks to base, "
                   "so its times are slower than the benchmark's):")
        out.append("")
        out.append(ncu_md.read_text().strip())
        out.append("")
    else:
        out.append("_Profiling table appears here after `bash profiling/profile_all.sh`._")
        out.append("")
    return "\n".join(out)


def main():
    rows = load_benchmark()
    text = README.read_text()
    if START not in text or END not in text:
        sys.exit(f"README.md is missing the {START} / {END} markers.")
    section = build_section(rows)
    new = re.sub(re.escape(START) + r".*?" + re.escape(END), lambda _: f"{START}\n{section}\n{END}", text,
                 flags=re.S)
    README.write_text(new)
    print("Updated the results section of README.md.")

    todos = new.count("TODO")
    if todos:
        print(f"README.md still has {todos} TODO(s): write your profiler observations before you push.")


if __name__ == "__main__":
    main()
