# Targeted GPU baseline and communication-hiding check

These are new measurements, not corrections to the retained historical CSVs.
Use the same instantiated Julia project/uenv as the main campaign. Run these
commands in Bash from the repository root on Daint. Each submission reserves
one exclusive GH200 node with four GPUs; computation runs through Slurm.
Finish any timing job before updating its checkout: later cases load the
source files again in fresh Julia processes.

## Inspect the plans (no allocation or Julia required)

```bash
bash benchmarks/second_benchmarks/gpu_recheck.slurm timings --dry-run
bash benchmarks/second_benchmarks/gpu_recheck.slurm profiles --dry-run
bash benchmarks/second_benchmarks/gpu_recheck.slurm profile-check --dry-run
```

`timings` plans 12 configurations and executes two passes in one allocation,
with the second in reverse order. Each case starts a fresh Julia process.
The protocol is the historical one: 200 timed steps, 20 warm-up steps per run,
two discarded runs and seven measured repetitions. It runs base and v1 at
8192 squared, as both a size sweep and strong scaling on 1, 2 and 4 GPUs.
Hiding is OFF/ON for multiple ranks, with one shared OFF reference at one rank.

In the historical CSVs, v1 at 8192 squared takes about 17.01 ms/step in `size`
and 23.08 ms/step in one-rank `strong_mpi`. All recorded physics, MPI, widths
and timing settings match. `benchmark.jl` only uses the experiment name as an
output label. These rechecks test reproducibility across processes on the
same node, not two different numerical algorithms.

## Submit the timing check

```bash
sbatch --uenv-passthrough=ignore --account=pde-on-gpu-2026 \
  benchmarks/second_benchmarks/gpu_recheck.slurm timings
```

Outputs are under `benchmarks/second_benchmarks/results/gpu_recheck/JOB_ID/`:

```text
metadata.txt                 allocation, settings and source hashes
cases.tsv                    original plan
pass-01/cases.tsv            first-pass order
pass-01/samples.csv          84 measured samples
pass-02/cases.tsv            reversed order
pass-02/samples.csv          84 measured samples
pass-XX/gpu-case-N/          per-rank device information and telemetry
COMPLETE                     all cases and CSV checks succeeded
```

Telemetry includes GPU UUID, clocks, power, temperature, utilization and
memory usage, sampled once per second for the whole worker lifetime. Every
rank records the node's GPU inventory; match its actual GPU using the UUID
printed by Julia in `swe_gpu_recheck.JOB_ID.out`. The sampler is active in
both timing passes; its overhead is not measured separately. N/A readings
are preserved. This coarse telemetry can expose different execution
conditions, but cannot by itself explain individual kernels.

Replace `JOB_ID` with the ID printed by sbatch:

```bash
run=benchmarks/second_benchmarks/results/gpu_recheck/JOB_ID
test -f "$run/COMPLETE"
python3 benchmarks/second_benchmarks/benchmark_data.py validate "$run/pass-01/samples.csv"
python3 benchmarks/second_benchmarks/benchmark_data.py validate "$run/pass-02/samples.csv"
```

Do not concatenate the passes: sample numbers repeat. Compare medians and
quartiles for each pass, then compare the passes. Compute ms/step as
`1000 * median(runtime_s) / steps`. Use each solver's one-rank `strong_mpi`
reference from the same pass for speedup, and divide speedup by GPU count
for efficiency. Compare `size` against the matching one-rank strong reference.
Agreement here would not establish the cause of the historical timing gap.

## Submit the hiding profiles separately

First verify one small-grid configuration on four ranks. In particular, this
checks the Julia/MPI/OpenSSL loader under the actual installed Nsight version:

```bash
sbatch --uenv-passthrough=ignore --account=pde-on-gpu-2026 --time=00:30:00 \
  benchmarks/second_benchmarks/gpu_recheck.slurm profile-check
```

The check writes `results/gpu_profile_checks/JOB_ID/` (relative to this
directory). It uses the normal 200-step/warm-up capture protocol, but only
base at 1024 squared, four ranks, hiding OFF. Require `COMPLETE` and four
nonempty `.nsys-rep` files before submitting the full four-configuration job:

```bash
sbatch --uenv-passthrough=ignore --account=pde-on-gpu-2026 \
  benchmarks/second_benchmarks/gpu_recheck.slurm profiles
```

Nsight Systems (`nsys`) must be executable inside the worker's Julia uenv.
The worker checks this and records its version before starting Julia. If a
site-provided executable is outside that PATH, export its absolute path as
`SWE_NSYS` before submission. No Nsight module/path is assumed by this repo.

The initial profiling job 5519918 failed before solver initialization: its
process loaded `/usr/lib64/libcrypto.so.3`, lacking `OPENSSL_3.3.0` required
by the uenv's and Julia's libssl. Ordinary timing workers loaded successfully.
This is evidence of a loader-environment conflict under profiling; the exact
dependency that first loaded the system library has not been traced.

`profile_gpu.sh` now probes `using MPI` in an unprofiled Julia process in
the same worker uenv and discovers the actual loaded libcrypto path. A child
wrapper under Nsight prepends that path to `LD_PRELOAD` immediately before
executing Julia, preserving the profiler's injected libraries. This follows
the Linux [dynamic loader's preload mechanism](https://man7.org/linux/man-pages/man8/ld.so.8.html).
It does not alter the environment of ordinary timing workers or the parent
Nsight executable. Each `trace-CASE-RANK-libraries.txt` records the selected
library, hash and target preload list. A failed probe stops the case; an
explicit readable path can be supplied with `SWE_PROFILE_LIBCRYPTO`.
This workaround still requires the cluster `profile-check` run to establish
compatibility with the installed tool and uenv.

This job uses the base solver on four GPUs. The case/trace mapping is:

| Case | Global grid | Hiding | Trace prefix |
| --- | --- | --- | --- |
| 1 | 1024 x 1024 | OFF | `trace-1-RANK` |
| 2 | 1024 x 1024 | ON | `trace-2-RANK` |
| 3 | 8192 x 8192 | OFF | `trace-3-RANK` |
| 4 | 8192 x 8192 | ON | `trace-4-RANK` |

Outputs are under `benchmarks/second_benchmarks/results/gpu_profiles/JOB_ID/`.
Expect 16 `.nsys-rep` files (four cases times four ranks), plus the plans,
metadata, GPU diagnostics, a `PROFILED` marker and `profiled_samples.csv`.
Only the first measured repetition is captured, after both discarded runs
and the per-run warm-up. All 200 steps, CFL reductions and final GPU
synchronization are included. A barrier inside capture ensures all ranks
have enabled profiling before the timed work starts. Initialization, warm-up,
GC and post-step physical diagnostics are excluded. The process continues
after capture stops, so CSV validation still checks four samples per case.

The capture uses `CUDA.@profile external=true` and Nsight's
`--capture-range=cudaProfilerApi --capture-range-end=stop --kill=none`, following
the [CUDA.jl profiling interface](https://cuda.juliagpu.org/stable/development/profiling/)
and [Nsight Systems capture controls](https://docs.nvidia.com/nsight-systems/UserGuide/).
It also passes `--cuda-event-trace=false` to avoid the additional device-side
event tracing, whose documented overhead and possible false stream dependencies
would interfere with the communication-hiding investigation. CUDA kernels,
CUDA API calls and MPI calls remain traced.
The remaining repetitions also run under Nsight: **none of this job's timings
should be used to calculate production speedups**.

Download and open the reports in Nsight Systems. Compare CUDA streams,
kernel launches, transfers and MPI calls in OFF/ON at the same size. Inspect
all ranks when attributing waits; do not add overlapping kernel durations and
interpret their sum as wall time. Distinguish CFL collective reductions from
halo exchange. A timeline can show overlap, but does not provide a complete
memory-bandwidth or cache explanation for superlinear scaling.

## Retain the evidence

Keep both complete output directories and their matching
`swe_gpu_recheck.JOB_ID.out` / `.err` files. Record the submitted commit and
any dirty source changes (the launcher captures status and source hashes).
Large Nsight reports can stay outside Git; retain their location/checksums
with the analysis. Do not overwrite or merge them into the historical campaign.

The cluster runs are still required. No new measurements or causal explanation
of the historical timing gap are claimed by adding these launchers.
