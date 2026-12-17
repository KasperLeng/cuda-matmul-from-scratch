#!/usr/bin/env python3
"""Runs ONE kernel once inside a cudaProfilerStart/Stop range, for Nsight Compute.

Not useful on its own; profiling/profile_all.sh runs it under ncu like this:

    ncu --profile-from-start off --set full -o results/ncu/naive_4096 \
        python profiling/profile_kernel.py --kernel naive --size 4096

--profile-from-start off makes ncu ignore everything (input generation,
warm-up launches) until torch.cuda.profiler.start(), so the report contains
exactly the launch we care about.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

import sgemm  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kernel", required=True, choices=sgemm.ORDER)
    p.add_argument("--size", type=int, default=4096)
    p.add_argument("--warmup", type=int, default=2)
    args = p.parse_args()

    sgemm.disable_tf32()
    n = args.size
    a = torch.rand(n, n, device="cuda") * 2 - 1
    b = torch.rand(n, n, device="cuda") * 2 - 1
    c = torch.empty(n, n, device="cuda")

    if args.kernel == sgemm.BASELINE:
        def run():
            torch.matmul(a, b, out=c)
    else:
        ext, kid = sgemm.ext(), sgemm.KERNELS[args.kernel]

        def run():
            ext.sgemm_out(a, b, c, kid)

    for _ in range(args.warmup):
        run()
    torch.cuda.synchronize()

    torch.cuda.profiler.start()
    run()
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()


if __name__ == "__main__":
    main()
