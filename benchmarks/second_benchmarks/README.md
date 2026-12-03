# CPU and GPU benchmarks

Run commands from the repository root. The benchmark suite accepts flags for
solvers, backends, grids, thread/rank counts, communication hiding and timing.

| File | Purpose |
| --- | --- |
| `benchmark.jl` | Measure one configuration in a fresh Julia process |
| `benchmark_data.py` | Plan configurations and validate/summarize CSV samples |
| `suite.slurm` | Validate the allocation and launch the selected configurations |
| `final_campaign.sh` | Exact historical submission script retained as a record of the completed campaign |
| `bind_numa.py` | Bind a worker to the requested cores within one NUMA domain |
| `plot.py` | Generate runtime, scaling and serial-relative figures |
| `plot_results.py` | Rebuild the curated final comparison figures |

`suite.slurm`, `benchmark.jl`, `benchmark_data.py` and `plot.py` operate on
new configurations and explicitly supplied CSV files. Planning and measurement
require no existing results, metadata or predefined dataset layout.

The completed campaign is documented separately in
[results/README.md](results/README.md). `plot_results.py` is an optional helper
for its saved figures. The original campaign in
[../first_benchmarks](../first_benchmarks/) remains separate.

For the targeted one-GPU baseline check and hiding traces, see
[GPU_RECHECK.md](GPU_RECHECK.md). `gpu_recheck.slurm` reuses this suite and
writes new results separately from the retained campaign.

## Dependencies

Julia and the project dependencies are required for measurements. The planner
uses Python 3.6+ and its standard library. Plotting requires Matplotlib 3.3+.

```bash
python3 -m pip install -r requirements.txt
```

The launcher targets Daint GH200 nodes with NVIDIA Grace / Neoverse-V2 CPUs.
Before running Julia, it checks the architecture and CPU model on every node.
See the [CSCS Slurm documentation](https://docs.cscs.ch/running/slurm/) and
[Daint documentation](https://docs.cscs.ch/clusters/daint/).

## Submit a custom campaign

Slurm allocation options go before the script path. Benchmark flags go after it.

```bash
sbatch --uenv-passthrough=ignore --account=pde-on-gpu-2026 \
    benchmarks/second_benchmarks/suite.slurm \
    --output-dir benchmark_runs/cpu_comparison \
    --backend cpu --solvers xpu xpu_v1 cpu_v2 \
    --experiments strong_mpi weak_mpi --strong-nx 4096 --weak-nx 512 \
    --ranks 1 2 4 8 --threads-per-rank 4 --hide-communication both \
    --steps 200 --warmup-steps 20 --warmup-runs 2 --repeats 7

sbatch --uenv-passthrough=ignore --account=pde-on-gpu-2026 --gpus-per-node=4 \
    benchmarks/second_benchmarks/suite.slurm \
    --output-dir benchmark_runs/gpu_comparison \
    --backend gpu --solvers xpu xpu_v1 \
    --experiments size strong_mpi weak_mpi --nx 1024 4096 \
    --strong-nx 4096 8192 --weak-nx 2048 --ranks 1 2 4 \
    --hide-communication both --repeats 7
```

`--output-dir PATH` selects a new directory anywhere in your workspace. It
contains `cases.tsv`, `metadata.txt` and `samples.csv`. When omitted, the
launcher creates `results/runs/JOB_NAME-JOB_ID/`. Existing output directories are never
reused. Metadata records the command, allocation, CPU report, Git revision and
source hashes. Standard Slurm output/error logs are written in the submission
directory. Plotting is a separate operation.

Inspect the plan without submitting or writing samples:

```bash
bash benchmarks/second_benchmarks/suite.slurm --help
bash benchmarks/second_benchmarks/suite.slurm \
    --backend gpu --solvers xpu xpu_v1 --experiments strong_mpi \
    --strong-nx 8192 --ranks 1 2 4 --hide-communication both --dry-run
```

On Windows, use `python benchmarks/second_benchmarks/benchmark_data.py plan`
with the same flags and `--dry-run`.

## Solver selection

| Flag and alias | Source | Backend |
| --- | --- | --- |
| `serial` | `src/ShallowWater2D.jl` | Serial CPU |
| `xpu`, `base` | `src/ShallowWater2D_xPU_MPI.jl` | CPU or CUDA, y-slabs |
| `xpu_v1`, `v1` | `src/ShallowWater2D_xPU_MPI_v1.jl` | CPU or CUDA, Cartesian MPI |
| `cpu_v2`, `cpu` | `src/ShallowWater2D_CPU_v2.jl` | CPU, fused/SIMD kernels |
| `gpu_v2`, `gpu` | `src/ShallowWater2D_GPU_v2.jl` | Experimental CUDA implementation |
| `xpu_v2`, `v2` | `src/ShallowWater2D_xPU_MPI_v2.jl` | Optional earlier xPU implementation |

Names are case-insensitive. CPU defaults are serial, base, v1 and CPU_v2.
GPU defaults are serial, base and v1. With `--backend both`, the xPU solvers
run on both backends and CPU_v2 runs on CPU. GPU_v2 and xPU_v2 require explicit
selection. The CSV name `v2` always identifies xPU_v2.

CUDA scaling uses one GPU per MPI rank. Thread sweeps apply only to CPU and
are omitted for CUDA. The size sweep uses one rank and one host thread.
GPU selection happens before allocation, using the Slurm-visible device or
the node-local rank. MPI GPU runs require CUDA-aware MPI. The launcher sets
`MPICH_GPU_SUPPORT_ENABLED=1`, `IGG_CUDAAWARE_MPI=1`, `--gpus-per-task=1`
and `--gpu-bind=single:1`.

## Benchmark flags

| Flag | Meaning and default |
| --- | --- |
| `--output-dir PATH` | Launcher-only option selecting a new output directory |
| `--solvers NAME ...` | Select solver names or aliases from the table above |
| `--backend cpu/gpu/both` | xPU backend; default `cpu` |
| `--experiments NAME ...` | `size`, `strong_threads`, `strong_mpi`, `weak_threads`, `weak_mpi`; default `all` |
| `--experiments strong/weak` | Both thread and MPI variants of that experiment |
| `--threads N ...` | Thread sweep; default 1, 2, 4, 8, 16, 32, 64, 72 |
| `--ranks N ...` | MPI sweep; default CPU 1..64 in powers of two, GPU 1, 2, 4 |
| `--threads-per-rank N` | Fixed CPU threads in MPI sweeps; default 4 |
| `--gpu-threads-per-rank N` | Fixed host threads per GPU rank; default 1 |
| `--nx N ...`, `--ny N ...` | Size/strong grids; omitted ny gives squares |
| `--strong-nx N ...`, `--strong-ny N ...` | Override strong grids independently of size |
| `--weak-nx N ...`, `--weak-ny N ...` | Base grid per worker; default 512 by 512 |
| `--grid-mode paired/product` | Pair grid dimensions or take their Cartesian product |
| `--weak-shape balanced/x/y` | Grow both dimensions or only the selected dimension |
| `--hide-communication off/on/both` | Communication hiding; default `off` |
| `--hide-communication` | Equivalent to `on` |
| `--no-hide-communication` | Equivalent to `off` |
| `--boundary-width BX BY` | Boundary bands; default base (8,2), other solvers (2,2) |
| `--mpi`, `--no-mpi` | MPI is enabled by default, including at one rank |
| `--serial-baseline` | Add serial measurements for every global grid in the plan |
| `--steps N` | Timed steps; default 200 |
| `--warmup-steps N` | Steps outside the timer in every run; default 20 |
| `--warmup-runs N` | Whole runs discarded before measurement; default 2 |
| `--repeats N` | Measured repetitions; default 9, minimum 4 |
| `--case NAME` | `circular_dam_break` (default), `planar_dam_break`, `lake_rest` |
| `--cfl X`, `--lx X`, `--ly X` | CFL and physical domain; default 0.5, 20, 20 |
| `--uenv NAME`, `--view NAME` | Daint environment; default `julia/26.3:v1`, `juliaup` |
| `--skip-invalid` | Skip unsupported configurations and print their reasons |
| `--dry-run` | Print the plan without writing files or launching measurements |

Without `--nx`, size uses 128..4096 in powers of two and strong uses 4096 squared.
A single dimension can be paired with a longer list. Setting `--strong-nx`
without `--strong-ny` selects square strong grids independently of size grids.
The base solver requires ny divisible by the rank count. Cartesian solvers
allow uneven blocks, subject to minimum local dimensions and boundary widths.
The planner validates these constraints before launching Julia.

Hiding requires MPI and at least two ranks. With `both`, a one-rank OFF
measurement supplies the baseline for both curves. On CPU, boundary work
precedes nonblocking MPI requests and interior tiles poll `MPI.Testall`.
On CUDA, boundary and interior work use separate streams. An ON configuration
can take longer than OFF when its overhead exceeds the communication saved.

## NUMA placement and multi-node runs

Choose the allocation with sbatch options such as `--nodes`, `--ntasks` and
`--cpus-per-task`. Benchmark `--ranks` and `--threads-per-rank` select what each
measured case actually uses within that allocation. For example:

```bash
SWE_NUMA=1 SWE_RANKS_PER_NODE=4 \
sbatch --uenv-passthrough=ignore --account=pde-on-gpu-2026 --nodes=4 \
    --ntasks=4 --ntasks-per-node=1 --cpus-per-task=288 \
    benchmarks/second_benchmarks/suite.slurm \
    --output-dir benchmark_runs/cpu_multinode \
    --backend cpu --solvers xpu xpu_v1 cpu_v2 \
    --experiments strong_mpi weak_mpi --strong-nx 4096 8192 \
    --weak-nx 512 --ranks 1 2 4 8 16 --threads-per-rank 18 \
    --hide-communication both --repeats 7
```

The launcher reserves an aligned Grace socket slice and restricts each worker
to the requested cores in one NUMA domain, checked from sysfs before Julia
starts. The log records the mask. GPU workers reserve one socket per rank.
The following environment variables also apply to custom suite submissions:

| Variable | Meaning |
| --- | --- |
| `SWE_NUMA=1` | Enable verified binding within one NUMA domain |
| `SWE_RANKS_PER_NODE=N` | Cap ranks per node and determine exact node counts |
| `SWE_FIXED_NODES=N` | Force this many nodes, with an equal number of ranks per node |
| `BENCHMARK_PYTHON=PATH` | Python executable used by the launcher |
| `SWE_TRACE_GPU=1` | Wrap GPU workers in Nsight Systems, which must be available in the uenv |
| `SWE_PROFILE_SAMPLE=N` | Trace only measured sample N after warm-up; default 1 |
| `SWE_NSYS=PATH` | Nsight Systems executable; default `nsys` from the worker PATH |
| `SWE_PROFILE_LIBCRYPTO=PATH` | Optional profile-target OpenSSL override; by default discover the library loaded by ordinary Julia/MPI |
| `SWE_GPU_DIAGNOSTICS=1` | Save per-rank GPU identity/state and one-second telemetry outside the timed loop |
| `SWE_PASSES=N` | Repeat the plan in the same allocation, reversing even passes; separate CSV per pass |

For fixed-node comparisons, set `SWE_FIXED_NODES` and choose rank counts
that divide evenly across those nodes. For thread sweeps within one NUMA
domain, use at most 72 threads per rank on Grace.

With `SWE_TRACE_GPU=1`, CUDA profiler API calls delimit one measured repetition,
including its CFL reductions and completed GPU work. Initialization, warm-up,
GC and final diagnostics are outside the capture. All samples from that
instrumented process are written to `profiled_samples.csv`; they must not be
used for speedup claims. The output directory has a `PROFILED` marker.
Profiling requires positive step and whole-run warm-ups.

With multiple passes, the root contains metadata and the original `cases.tsv`;
`pass-01/`, `pass-02/`, etc. each contain their actual plan, samples and optional
diagnostics/traces. Validate and plot passes separately: identical sample
numbers in distinct passes must not be concatenated. The launcher validates
each completed CSV and writes a root `COMPLETE` marker only after all passes
succeed; `RUNNING` remains if a worker or validation fails.

## Historical campaign script

`final_campaign.sh` is retained exactly as used for the completed campaign,
including its original solver list and allocation choices. It is a historical
record. Use `suite.slurm` and its flags for new measurements. The historical
script may require adaptation to a future launcher or cluster configuration.

## Plotting

```bash
python benchmarks/second_benchmarks/plot.py benchmark_runs/cpu_comparison/samples.csv
python benchmarks/second_benchmarks/plot.py PATH/samples.csv --plots strong
python benchmarks/second_benchmarks/plot.py FIRST.csv --also SECOND.csv THIRD.csv \
    --plots strong_mpi strong_mpi_runtime --out figures
```

An input CSV path is required. Only that file and any `--also` files are read.
The default output is a `plots/` directory beside the input CSV. Missing experiment families are
skipped. Use `--replace` to overwrite existing figures.

| Plot flag | Meaning |
| --- | --- |
| `--plots all/runtime/strong/weak/speedup/efficiency/serial` | Select a plot family; default `all` |
| `--plots NAME ...` | Select exact plot names listed below |
| `--also CSV ...` | Combine disjoint samples with matching physics and timing protocol |
| `--solvers NAME ...` | Filter solvers while retaining serial baselines |
| `--backend cpu/gpu/both` | Filter backend while retaining serial CPU baselines |
| `--hide-communication off/on/both` | Filter hiding modes |
| `--threads-per-rank N` | Filter MPI comparisons against serial |
| `--formats png pdf svg` | Output formats; default PNG and PDF |
| `--out PATH` | Output directory |
| `--replace` | Replace selected existing figures |

Exact names are `size`, `strong_threads`, `strong_mpi`, `weak_threads`,
`weak_mpi`, `strong_threads_runtime`, `strong_mpi_runtime`,
`weak_threads_runtime`, `weak_mpi_runtime`, `serial_speedup_threads`,
and `serial_speedup_mpi`.

Runtime curves show medians with interquartile shading. Strong speedup uses
that solver's measured one-worker baseline. Weak efficiency holds the base
cell count per worker fixed. If an ON curve lacks a one-worker measurement,
the matching OFF measurement is used. Historical ON baselines retain priority.
Serial comparisons require the same grid, case, CFL, domain and timing protocol.
Markers are measured configurations; connecting lines are visual guides.

## Measurement protocol

Each configuration starts a fresh Julia process and reuses its buffers across
runs. Every run restarts from the same initial state. Timing includes CFL,
updates, MPI and final GPU synchronization, and excludes reset, diagnostics,
I/O and the initial barrier. MPI records the slowest rank. BLAS/OpenMP use one
thread. Depth positivity and volume drift are checked after each run.

Validate a chosen CSV independently of its location:

```bash
python benchmarks/second_benchmarks/benchmark_data.py validate benchmark_runs/cpu_comparison/samples.csv
```

The 27-column CSV includes backend, GPU count, MPI/hiding flags, boundary widths,
physics and warm-up settings. Legacy 15/25-column CSVs remain readable. The
loader rejects duplicate samples, incomplete repetition groups and inconsistent
physical times. It does not establish coverage of an external plan by itself.
Ratio shading fixes the median baseline and does not propagate its uncertainty.
Repeated samples within one allocation do not measure between-node variability.
