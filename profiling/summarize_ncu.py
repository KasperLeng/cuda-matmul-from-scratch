#!/usr/bin/env python3
"""Pulls the headline metrics out of every Nsight Compute report in a folder.

    python profiling/summarize_ncu.py                    # reads results/ncu/*.ncu-rep
    python profiling/summarize_ncu.py --ncu /path/to/ncu

Writes results/ncu_summary.csv and results/ncu_summary.md (a Markdown table
that scripts/make_report.py copies into the README).

It asks ncu to export each report's raw metrics as CSV and picks out a few.
Metric names have been stable for years, but if a column comes out as "-",
that metric was not collected (smaller --set) or has a different name in your
ncu version: open the report in the GUI to see it.
"""

import argparse
import csv
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import sgemm  # noqa: E402  (only the kernel names; does not import torch)

# Our name -> candidate raw metric names (first one found wins).
RAW_METRICS = {
    "duration_us": ["gpu__time_duration.sum"],
    "sm_pct": ["sm__throughput.avg.pct_of_peak_sustained_elapsed"],
    "mem_pct": ["gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed"],
    "dram_pct": ["gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
                 "dram__throughput.avg.pct_of_peak_sustained_elapsed"],
    "l1_pct": ["l1tex__throughput.avg.pct_of_peak_sustained_active"],
    "occupancy_pct": ["sm__warps_active.avg.pct_of_peak_sustained_active"],
    "regs": ["launch__registers_per_thread"],
    "gld_sectors": ["l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum"],
    "gld_requests": ["l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum"],
    "smem_ld_conflicts": ["l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum"],
    "smem_st_conflicts": ["l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum"],
    "instructions": ["smsp__inst_executed.sum", "sm__inst_executed.sum"],
}

# Fallback: the human-readable names on the "details" page.
DETAILS_METRICS = {
    "duration_us": "Duration",
    "sm_pct": "Compute (SM) Throughput",
    "mem_pct": "Memory Throughput",
    "dram_pct": "DRAM Throughput",
    "l1_pct": "L1/TEX Cache Throughput",
    "occupancy_pct": "Achieved Occupancy",
    "regs": "Registers Per Thread",
}

# Warp stall reasons, in cycles per issued instruction, e.g.
# smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio
# (second pattern is a fallback in case a version only has the % form).
STALL_PATTERNS = [
    re.compile(r"^smsp__average_warps?_issue_stalled_([a-z_]+?)_per_issue_active\.ratio$"),
    re.compile(r"^smsp__warps?_issue_stalled_([a-z_]+?)_per_warp_active\.pct$"),
]

TIME_UNITS_TO_US = {"nsecond": 1e-3, "ns": 1e-3, "usecond": 1.0, "us": 1.0,
                    "msecond": 1e3, "ms": 1e3, "second": 1e6, "s": 1e6}

COLUMNS = ["kernel", "label", "size", "kernel_name", "duration_us", "sm_pct", "mem_pct", "dram_pct",
           "l1_pct", "occupancy_pct", "regs", "gld_sectors_per_request", "smem_bank_conflicts",
           "instructions", "top_stalls"]


def to_float(text):
    text = (text or "").strip().replace(",", "")
    try:
        return float(text)
    except ValueError:
        return None


def export(ncu, report, page):
    """Returns ncu's CSV export of one report page."""
    last = None
    for extra in (["--print-units", "base"], []):
        cmd = [ncu, "--import", str(report), "--page", page, "--csv", *extra]
        last = subprocess.run(cmd, capture_output=True, text=True)
        if last.returncode == 0 and "Kernel Name" in last.stdout:
            return last.stdout
    raise RuntimeError(f"`{' '.join(cmd)}` failed:\n{last.stderr.strip()}")


def parse_raw(text):
    """Raw page: one header row of metric names, one row of units, one row per kernel."""
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if '"Kernel Name"' in line)
    rows = [r for r in csv.reader(lines[start:]) if r]
    header = rows[0]
    has_units = len(rows) > 1 and to_float(rows[1][0]) is None
    units = rows[1] if has_units else [""] * len(header)
    kernels = []
    for r in rows[2 if has_units else 1:]:
        if to_float(r[0]) is None:
            continue
        kernels.append({h: (v, u) for h, v, u in zip(header, r, units)})
    return kernels


def value(kernel_row, name):
    if name not in kernel_row:
        return None
    text, unit = kernel_row[name]
    v = to_float(text)
    if v is not None and unit in TIME_UNITS_TO_US:
        v *= TIME_UNITS_TO_US[unit]
    return v


def summarize_raw(kernel_row):
    out = {}
    for key, names in RAW_METRICS.items():
        out[key] = next((v for v in (value(kernel_row, n) for n in names) if v is not None), None)
    stalls = []
    for pattern in STALL_PATTERNS:
        for name in kernel_row:
            m = pattern.match(name)
            if m and m.group(1) != "selected":  # "selected" = issuing, not a stall
                v = value(kernel_row, name)
                if v:
                    stalls.append((v, m.group(1)))
        if stalls:
            break
    stalls.sort(reverse=True)
    out["top_stalls"] = ", ".join(f"{reason} ({v:.1f})" for v, reason in stalls[:2])
    out["kernel_name"] = kernel_row.get("Kernel Name", ("", ""))[0]
    return out


def fill_from_details(text, out):
    lines = text.splitlines()
    start = next((i for i, line in enumerate(lines) if '"Metric Name"' in line), None)
    if start is None:
        return
    found = {}
    for r in csv.DictReader(lines[start:]):
        found.setdefault(r.get("Metric Name"), (r.get("Metric Value"), r.get("Metric Unit", "")))
    for key, label in DETAILS_METRICS.items():
        if out.get(key) is None and label in found:
            text_value, unit = found[label]
            v = to_float(text_value)
            if v is not None and unit in TIME_UNITS_TO_US:
                v *= TIME_UNITS_TO_US[unit]
            out[key] = v


def summarize_report(ncu, report):
    kernels = parse_raw(export(ncu, report, "raw"))
    if not kernels:
        raise RuntimeError(f"no kernels in {report}")
    # cuBLAS can launch more than one kernel; keep the one that took longest.
    summaries = [summarize_raw(k) for k in kernels]
    best = max(summaries, key=lambda s: s.get("duration_us") or 0)
    if any(best.get(k) is None for k in DETAILS_METRICS):
        try:
            fill_from_details(export(ncu, report, "details"), best)
        except (RuntimeError, StopIteration):
            pass
    if best.get("gld_sectors") and best.get("gld_requests"):
        best["gld_sectors_per_request"] = best["gld_sectors"] / best["gld_requests"]
    conflicts = [best.get("smem_ld_conflicts"), best.get("smem_st_conflicts")]
    if any(c is not None for c in conflicts):
        best["smem_bank_conflicts"] = sum(c or 0 for c in conflicts)
    return best


def fmt(v, digits=1):
    if v is None or v == "":
        return "-"
    if isinstance(v, float):
        if abs(v) >= 1e6:
            return f"{v / 1e6:.1f}M"
        if abs(v) >= 1e4:
            return f"{v / 1e3:.0f}k"
        return f"{v:.{digits}f}"
    return str(v)


def markdown(rows):
    head = ("| Step | Time (µs) | SM % | Memory % | DRAM % | Occupancy % | Regs/thread "
            "| Global-load sectors/request | Smem bank conflicts | Top warp stalls |")
    lines = [head, "|" + "---|" * 10]
    for r in rows:
        lines.append(
            f"| {r['label']} | {fmt(r.get('duration_us'), 0)} | {fmt(r.get('sm_pct'))} | {fmt(r.get('mem_pct'))} "
            f"| {fmt(r.get('dram_pct'))} | {fmt(r.get('occupancy_pct'))} | {fmt(r.get('regs'), 0)} "
            f"| {fmt(r.get('gld_sectors_per_request'))} | {fmt(r.get('smem_bank_conflicts'), 0)} "
            f"| {r.get('top_stalls') or '-'} |")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", type=Path, default=ROOT / "results" / "ncu")
    p.add_argument("--ncu", default=shutil.which("ncu") or "/usr/local/cuda/bin/ncu")
    p.add_argument("--out", type=Path, default=ROOT / "results" / "ncu_summary.csv")
    args = p.parse_args()

    reports = sorted(args.dir.glob("*.ncu-rep"))
    if not reports:
        sys.exit(f"No .ncu-rep files in {args.dir}. Run profiling/profile_all.sh first.")

    rows = []
    for rep in reports:
        kernel, _, size = rep.stem.rpartition("_")
        if kernel not in sgemm.LABELS:
            print(f"skipping {rep.name}: unknown kernel name")
            continue
        try:
            s = summarize_report(args.ncu, rep)
        except Exception as e:  # keep going; one bad report shouldn't hide the rest
            print(f"could not read {rep.name}: {e}")
            continue
        s.update(kernel=kernel, label=sgemm.LABELS[kernel], size=size)
        rows.append(s)

    rows.sort(key=lambda r: (int(r["size"]) if r["size"].isdigit() else 0, sgemm.ORDER.index(r["kernel"])))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in COLUMNS})
    md = markdown(rows)
    args.out.with_suffix(".md").write_text(md + "\n")
    print(md)
    print(f"\nWrote {args.out} and {args.out.with_suffix('.md')}")


if __name__ == "__main__":
    main()
