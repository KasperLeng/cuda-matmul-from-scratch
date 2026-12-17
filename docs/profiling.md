# Profiling guide

How to collect the Nsight Compute reports, how to read them, and what to look for at each step. Write your own observations into the "Profiler notes" lines in the README: two or three sentences per step in the form *"ncu showed X, which means Y, so the next step does Z; afterwards X went from a to b."*

## Collecting the reports

```bash
bash profiling/profile_all.sh 4096        # every kernel + cuBLAS, --set full
bash profiling/profile_all.sh 2048        # faster
KERNELS="naive coalesced" bash profiling/profile_all.sh
```

Each kernel is launched twice as warm-up and then once inside `torch.cuda.profiler.start()/stop()`. The script runs ncu with `--profile-from-start off`, so only that one launch lands in `results/ncu/<kernel>_<size>.ncu-rep`. `--set full` replays the kernel dozens of times to collect every metric section, so the naive kernel at 4096³ takes a while. `--import-source yes` plus the `-lineinfo` build flag embed the CUDA source in the report, so the Source page works on another machine.

`profiling/summarize_ncu.py` then exports each report's raw metrics as CSV and builds `results/ncu_summary.md`, which `scripts/make_report.py` copies into the README.

### If ncu won't run

- **`ERR_NVGPUCTRPERM`**: the machine doesn't let your process read the GPU's performance counters. It's a driver setting on the host, which you can't change from inside a hosted notebook. Try a different runtime (Kaggle's GPU notebooks, or a cheap rented GPU from a cloud provider) for the profiling step only; the benchmark and tests don't need counters.
- **`ncu` not found**: set `NCU=/path/to/ncu`. On a machine with the CUDA toolkit it's usually `/usr/local/cuda/bin/ncu`.
- **A column in the summary shows "-"**: that metric wasn't collected or has a different name in your ncu version. Open the report in the GUI.

## Opening a report in the GUI

Download `results/ncu/*.ncu-rep` and open them in the Nsight Compute desktop app (free from NVIDIA's developer site; viewing reports does not need an NVIDIA GPU). Open two reports and use *Add Baseline* to diff one step against the previous one: every metric then shows its change.

Sections worth reading, in order:

1. **GPU Speed Of Light Throughput.** *Compute (SM) Throughput* vs *Memory Throughput*, as % of peak. Whichever is higher is roughly what you're limited by. If both are low, the kernel is latency-bound: not enough work in flight to hide memory or instruction latency.
2. **Memory Workload Analysis.** The memory chart shows traffic between DRAM, L2, L1 and shared memory. The tables show, for global loads, *Sectors/Req*: how many 32-byte sectors one warp-wide load instruction touched. Also *shared memory bank conflicts*.
3. **Occupancy.** Theoretical vs achieved warps per SM, and what limits theoretical occupancy (registers, shared memory, or block size).
4. **Warp State Statistics.** Average cycles a warp spends stalled on each reason per issued instruction. The biggest bar is your current limiter.
5. **Source** page. Per-line (CUDA or SASS) breakdown of instructions and stalls. Use it to find *which* load is the slow one.

## Glossary of the stall reasons you'll see

| Stall | Meaning | Typical fix |
|---|---|---|
| `long_scoreboard` | Waiting for a global/local memory load to return | More reuse (tiling), more loads in flight |
| `lg_throttle` | Too many global-memory instructions queued | Fewer, wider loads (`float4`) |
| `mio_throttle` | Too many shared-memory (MIO) instructions queued | More register reuse per shared load |
| `short_scoreboard` | Waiting for a shared-memory result | Same as above; bank conflicts make it worse |
| `barrier` | Waiting at `__syncthreads()` | More work between barriers, double buffering |
| `math_pipe_throttle` | The FMA pipe is busy | Nothing: this is what compute-bound looks like |
| `not_selected` | Warp was ready but another one issued | Healthy: there's more ready work than issue slots |
| `wait` | Fixed-latency dependency between instructions | More independent instructions (ILP) |

## What to look for at each step

These are predictions from how the code works. Check them against your reports; where they're wrong, that's the most interesting thing to write about.

**1 → 2 (coalescing).** In the naive kernel a warp's load of A touches 32 sectors (one per thread, 32 different rows) and its load of B touches 1 (all threads read the same address), so the average *global-load sectors/request* should be around 16. After coalescing it's 1 for A and 4 for B (32 floats = 128 B = 4 sectors), so around 2.5. Duration should drop by several times. Both kernels are still limited by the memory system (L1/TEX throughput high, `long_scoreboard`/`lg_throttle` stalls), not by math.

**2 → 3 (shared memory).** DRAM and L2 traffic should fall a lot because each loaded value is reused 32 times. The limiter moves on-chip: the L1/shared pipe stays busy and `mio_throttle` / `short_scoreboard` stalls grow, because every FMA still needs two shared loads. `barrier` stalls appear for the first time.

**3 → 4 (1D blocktiling).** Shared loads per FMA go from 2 to 9/8, so total instructions executed should drop and the share of FMAs among them rise. Registers per thread go up.

**4 → 5 (2D blocktiling).** Shared loads per FMA drop to 1/4. Expect compute (SM) throughput to become the larger of the two Speed Of Light numbers, registers around 120 per thread, and a lower achieved occupancy that no longer hurts. Shared-memory bank conflicts show up (the B sub-tile reads are strided by 8 floats).

**5 → 6 (vectorized).** Same arithmetic, fewer instructions: compare the instruction counts directly. Global loads are now 128-bit (`LDG.E.128`, sometimes with a suffix, in SASS) and the inner loop's shared loads are `LDS.128`. `lg_throttle` should shrink.

**6 vs cuBLAS.** Compare the two side by side in the GUI. cuBLAS typically runs fewer instructions per FLOP and has fewer stalls per instruction. The block size, grid size, registers and shared memory in its *Launch Statistics* hint at the tiling it uses. That gap is what the next steps in the README go after.

## Useful extras

```bash
# Register / shared-memory usage of every kernel at build time
SGEMM_VERBOSE_BUILD=1 python -c "import sgemm; sgemm.ext()"

# Quick text summary of one report without the GUI
ncu --import results/ncu/vectorized_4096.ncu-rep --page details

# Just the Speed Of Light numbers for one kernel, no report file
ncu --section SpeedOfLight python profiling/profile_kernel.py --kernel coalesced --size 2048
```

The last one profiles without `--profile-from-start off`, so it also prints the warm-up launches and the input-generation kernels. Look for the `sgemm_` lines.
