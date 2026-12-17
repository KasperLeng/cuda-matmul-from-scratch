#!/usr/bin/env bash
# Profiles every kernel (and cuBLAS) with Nsight Compute, then summarizes.
#
#   bash profiling/profile_all.sh            # 4096^3, full metric set
#   bash profiling/profile_all.sh 2048       # smaller, faster
#   KERNELS="naive coalesced" bash profiling/profile_all.sh
#
# Reports go to results/ncu/<kernel>_<size>.ncu-rep. Open them in the Nsight
# Compute GUI (free, runs on Mac/Windows/Linux without an NVIDIA GPU).
set -euo pipefail
cd "$(dirname "$0")/.."

SIZE="${1:-4096}"
SET="${2:-full}"
OUT=results/ncu
PYTHON="${PYTHON:-python}"
KERNELS="${KERNELS:-naive coalesced smem_tiling blocktiling_1d blocktiling_2d vectorized cublas}"

NCU="${NCU:-$(command -v ncu || true)}"
if [[ -z "$NCU" ]]; then
  for candidate in /usr/local/cuda/bin/ncu /usr/local/cuda/nsight-compute*/ncu /opt/nvidia/nsight-compute/*/ncu; do
    if [[ -x "$candidate" ]]; then NCU="$candidate"; break; fi
  done
fi
if [[ -z "$NCU" ]]; then
  echo "Could not find ncu (Nsight Compute CLI). Set NCU=/path/to/ncu." >&2
  exit 1
fi
echo "Using $("$NCU" --version | tail -n 1)"

mkdir -p "$OUT"
"$PYTHON" -c "import sgemm; sgemm.ext()"   # build the extension outside the profiler

for k in $KERNELS; do
  echo "== Profiling $k at ${SIZE}x${SIZE}x${SIZE} (set: $SET)"
  if ! "$NCU" --profile-from-start off --set "$SET" --import-source yes -f \
        -o "$OUT/${k}_${SIZE}" \
        "$PYTHON" profiling/profile_kernel.py --kernel "$k" --size "$SIZE"; then
    echo "" >&2
    echo "ncu failed. If the message mentions ERR_NVGPUCTRPERM, this machine does not" >&2
    echo "let you read GPU performance counters (a host setting you cannot change from" >&2
    echo "inside a notebook). Try another runtime (see docs/profiling.md)." >&2
    exit 1
  fi
done

"$PYTHON" profiling/summarize_ncu.py --dir "$OUT" --ncu "$NCU"
