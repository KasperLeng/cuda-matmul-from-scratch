#!/usr/bin/env python3
"""Times every kernel against cuBLAS on square matrices and writes results/benchmark.csv.

    python bench/benchmark.py                       # all kernels, sizes 128..4096
    python bench/benchmark.py --sizes 1024 4096 --kernels vectorized cublas

Method: inputs and output are preallocated, each kernel is checked against
cuBLAS first, warmed up, then timed with CUDA events around a batch of
back-to-back launches. That measurement is repeated --reps times and the
median is reported. GFLOPS = 2*M*N*K / time.
"""

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

import sgemm  # noqa: E402

FIELDS = ["gpu", "kernel", "label", "M", "N", "K", "ms_median", "ms_min", "gflops",
          "pct_of_cublas", "speedup_vs_naive", "max_abs_err", "correct"]


def make_runner(kernel, a, b, c):
    if kernel == sgemm.BASELINE:
        return lambda: torch.matmul(a, b, out=c)
    kid = sgemm.KERNELS[kernel]
    ext = sgemm.ext()
    return lambda: ext.sgemm_out(a, b, c, kid)


def time_ms(fn, min_time_s, reps):
    """Median and min milliseconds per call."""
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    # One timed call to decide how many launches make a batch of ~min_time_s.
    start.record()
    fn()
    end.record()
    end.synchronize()
    single_ms = max(start.elapsed_time(end), 1e-3)
    iters = int(min(1000, max(1, math.ceil(min_time_s * 1000 / single_ms))))

    samples = []
    for _ in range(reps):
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / iters)
    return statistics.median(samples), min(samples)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sizes", type=int, nargs="+", default=[128, 256, 512, 1024, 2048, 4096])
    p.add_argument("--kernels", nargs="+", default=sgemm.ORDER, choices=sgemm.ORDER)
    p.add_argument("--reps", type=int, default=5, help="timed batches per kernel and size")
    p.add_argument("--min-time", type=float, default=0.2, help="seconds per timed batch")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--out", type=Path, default=ROOT / "results" / "benchmark.csv")
    args = p.parse_args()

    if not torch.cuda.is_available():
        sys.exit("No CUDA GPU found. On Colab: Runtime > Change runtime type > T4 GPU.")

    sgemm.disable_tf32()
    info = sgemm.gpu_info()
    print(f"GPU: {info['name']} (sm_{info['compute_capability'].replace('.', '')}, "
          f"{info['sm_count']} SMs), torch {info['torch']}, CUDA {info['cuda']}")
    if any(k in sgemm.KERNELS for k in args.kernels):
        print("Building the extension (first run only)...", flush=True)
        sgemm.ext()

    rows = []
    for n in args.sizes:
        M = N = K = n
        g = torch.Generator(device="cuda").manual_seed(n)
        a = torch.rand(M, K, device="cuda", generator=g) * 2 - 1
        b = torch.rand(K, N, device="cuda", generator=g) * 2 - 1
        c = torch.empty(M, N, device="cuda")
        reference = torch.matmul(a, b)
        atol = 2e-4 * math.sqrt(K) + 2e-5

        for kernel in args.kernels:
            if kernel != sgemm.BASELINE:
                m_mult, n_mult, k_mult = sgemm.ext().tile_requirement(sgemm.KERNELS[kernel])
                if M % m_mult or N % n_mult or K % k_mult:
                    print(f"  skip {kernel} at {n}: needs multiples of {m_mult}/{n_mult}/{k_mult}")
                    continue
            fn = make_runner(kernel, a, b, c)

            c.fill_(float("nan"))
            fn()
            torch.cuda.synchronize()
            err = (c - reference).abs().max().item()
            correct = math.isfinite(err) and err <= atol + 2e-4 * reference.abs().max().item()

            for _ in range(args.warmup):
                fn()
            torch.cuda.synchronize()
            ms_med, ms_min = time_ms(fn, args.min_time, args.reps)
            gflops = 2.0 * M * N * K / (ms_med * 1e-3) / 1e9

            rows.append(dict(gpu=info["name"], kernel=kernel, label=sgemm.LABELS[kernel], M=M, N=N, K=K,
                             ms_median=ms_med, ms_min=ms_min, gflops=gflops, max_abs_err=err,
                             correct=correct))
            flag = "" if correct else "   <-- WRONG RESULT"
            print(f"  {n:5d}  {sgemm.LABELS[kernel]:22s} {ms_med:9.3f} ms  {gflops:9.1f} GFLOPS{flag}", flush=True)

    # Relative numbers per size.
    for n in args.sizes:
        same = [r for r in rows if r["M"] == n]
        base = next((r["gflops"] for r in same if r["kernel"] == sgemm.BASELINE), None)
        naive = next((r["gflops"] for r in same if r["kernel"] == "naive"), None)
        for r in same:
            r["pct_of_cublas"] = 100.0 * r["gflops"] / base if base else ""
            r["speedup_vs_naive"] = r["gflops"] / naive if naive else ""

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    (args.out.parent / "gpu_info.json").write_text(json.dumps(info, indent=2))
    print(f"\nWrote {args.out}")

    if any(not r["correct"] for r in rows):
        sys.exit("Some kernels produced wrong results; see the rows marked WRONG RESULT.")


if __name__ == "__main__":
    main()
