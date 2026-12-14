# Benchmarks

This directory contains the benchmark runner, the CSVs behind the current
results, and 13 figures. The plots below are embedded as PNG previews; each
preview links to the original vector PDF. Run commands from the repository
root in a Bash shell.

For the figures in the presentation, start with [the measured results](#results).
To rebuild the graphs from the CSVs, skip to [Regenerate the retained figures](#regenerate-the-retained-figures).
A new Daint allocation is only needed to collect new cluster timings. Slides 9–11
show the single-device, scaling and overlap experiments. [Course slides](../docs/Oceanography.pdf)

## Files and workflow

| File or directory | Use |
| --- | --- |
| `benchmark_data.py` | Plan configurations and validate raw sample CSVs; Python standard library only |
| `suite.slurm` | Submit a planned campaign on Daint, launch workers, validate samples and produce plots |
| `benchmark.jl` | Measure one solver/grid/resource configuration; normally called by `suite.slurm` |
| `plot.py` | Analyze and plot a new or existing sample CSV |
| `plot_results.py` | Regenerate the 13 retained comparisons using `figures.json` |
| `figures.json` | Dataset paths, plot types and filters for those comparisons |
| `data/` | Eight sample CSVs and one representative GPU timeline CSV |
| `figures/` | Vector PDFs, PNG previews and the generated figure index |

Regression checks live in [`../tests/test_benchmarks.py`](../tests/test_benchmarks.py).
New measurements go to ignored `benchmarks/runs/`, keeping the retained dataset
separate from working runs.

## Prepare the environment

Planning and CSV validation need Python. Plotting additionally needs Matplotlib:

```bash
python -m pip install -r requirements.txt
export BENCHMARK_PYTHON=python3
```

Set `BENCHMARK_PYTHON` to an absolute executable path when using a virtual
environment; this is the Python invoked inside the allocation. Measurements
require the instantiated repository Julia project (`julia --project=.`).
The checked-in launcher targets Daint GH200 nodes with NVIDIA Grace CPUs and
CUDA-aware MPI; it checks the allocated hardware before running a worker.
The current worker environment defaults to `julia/26.3:v1` and `juliaup`;
`--uenv` and `--view` override those planner settings.

## Run benchmarks

### 1. Inspect a plan without running Julia

For example, compare Base and v1 on a fixed 8192 x 8192 grid using 1, 2 and 4
GPUs, with communication hiding OFF and ON:

```bash
python benchmarks/benchmark_data.py plan \
  --backend gpu --solvers xpu xpu_v1 --experiments strong_mpi \
  --strong-nx 8192 --ranks 1 2 4 --hide-communication both \
  --steps 200 --warmup-steps 20 --warmup-runs 2 --repeats 7 --dry-run
```

This prints 10 configurations and runs no simulation. The one-GPU reference
is measured once with hiding OFF. Use `--out plan.tsv` instead of `--dry-run`
to save a new plan file. The launcher can also print the plan with
`bash benchmarks/suite.slurm ... --dry-run`.

Solver names are `serial`, `xpu`/`base`, `xpu_v1`/`v1`, `cpu_v2` and `gpu_v2`.
Base and v1 support CPU or GPU backends; `serial` and `cpu_v2` use CPU, and
`gpu_v2` uses CUDA. The retained GPU comparisons cover Base and v1.

### 2. Submit the selected campaign

Slurm resource options go **before** `suite.slurm`; benchmark options go
**after** it. This allocates one node with four GPUs for the plan above:

```bash
sbatch --uenv-passthrough=ignore --account=pde-on-gpu-2026 \
  --nodes=1 --gpus-per-node=4 \
  benchmarks/suite.slurm \
  --backend gpu --solvers xpu xpu_v1 --experiments strong_mpi \
  --strong-nx 8192 --ranks 1 2 4 --hide-communication both \
  --steps 200 --warmup-steps 20 --warmup-runs 2 --repeats 7 \
  --plots strong_mpi_runtime strong_mpi hiding
```

For two independent timing passes in the same allocation, prefix that command
with `SWE_PASSES=2`. Each pass gets its own CSV; the second reverses the plan.
Keep independent passes as separate datasets when plotting them.

CPU thread scaling on one node, with one MPI rank:

```bash
sbatch --uenv-passthrough=ignore --account=pde-on-gpu-2026 --nodes=1 \
  benchmarks/suite.slurm \
  --backend cpu --solvers xpu xpu_v1 cpu_v2 --experiments strong_threads \
  --strong-nx 4096 --threads 1 2 4 8 16 32 64 72 \
  --steps 200 --warmup-steps 20 --warmup-runs 2 --repeats 7
```

CPU MPI scaling uses `--experiments strong_mpi --ranks ...` and
`--threads-per-rank N`; request enough nodes for `ranks * N` CPU threads.
For GPU weak scaling up to 16 GPUs, allocate four nodes and keep the number
of cells per GPU fixed:

```bash
sbatch --uenv-passthrough=ignore --account=pde-on-gpu-2026 \
  --nodes=4 --ntasks=16 --ntasks-per-node=4 --cpus-per-task=1 --gpus-per-node=4 \
  benchmarks/suite.slurm \
  --backend gpu --solvers xpu --experiments weak_mpi \
  --weak-nx 4096 --ranks 1 2 4 8 16 --hide-communication both \
  --steps 200 --warmup-steps 20 --warmup-runs 2 --repeats 7
```

| Selection | Meaning |
| --- | --- |
| `--experiments size --nx 128 256 512 ...` | Sweep global grid sizes with one worker |
| `--experiments strong_threads` | Fixed global grid, varying CPU threads in one rank |
| `--experiments strong_mpi` | Fixed global grid, varying MPI ranks |
| `--experiments weak_threads` or `weak_mpi` | Fixed work per thread or rank |
| `--strong-nx`, `--strong-ny` | Global dimensions for strong scaling |
| `--weak-nx`, `--weak-ny` | Base dimensions per worker for weak scaling |
| `--threads-per-rank` / `--gpu-threads-per-rank` | Host threads per CPU/GPU MPI rank |
| `--hide-communication off/on/both` | Select communication-hiding modes |
| `--case`, `--cfl`, `--lx`, `--ly` | Physical problem and timestep parameters |
| `--serial-baseline` | Add measured serial references at the selected global sizes |

The launcher uses one GPU per GPU MPI rank. It refuses configurations that do
not fit the allocation. `--experiments all` selects a broad campaign; use an
explicit experiment and inspect the plan before requesting resources.

### 3. Find, validate and plot the output

The default output is `benchmarks/runs/JOB_NAME-JOB_ID/`. Set
`--output-dir PATH` to choose another **new** directory. Each run contains the
plan, sample CSV and run metadata; with multiple passes, samples and figures
are inside `pass-01/`, `pass-02/`, etc.

The worker restarts the physical problem for every repetition, executes the
warm-up steps, discards the requested whole warm-up runs and times the selected
number of steps. GPU work is synchronized before stopping the timer; MPI runs
record the maximum rank time. Depth and volume checks run outside the timer.

A completed pass is CSV-validated and plotted automatically. Its
`MEASUREMENTS_COMPLETE` marker means the samples validated; the run-level
`COMPLETE` marker means all passes and requested plots finished. Use
`--no-plots` for measurements only, or `--plot-formats pdf png` for both formats.

After replacing `RUN` with the actual output directory:

```bash
python benchmarks/benchmark_data.py validate RUN/samples.csv
python benchmarks/plot.py RUN/samples.csv \
  --plots strong_mpi_runtime strong_mpi hiding --out RUN/figures
```

This regenerates plots without rerunning the solver. For a pair of independent
passes, use named datasets, which keep their references separate:

```bash
python benchmarks/plot.py \
  --dataset pass1=benchmarks/data/gpu_pass_01.csv \
  --dataset pass2=benchmarks/data/gpu_pass_02.csv \
  --solvers base --grids 8192x8192 --experiments strong_mpi \
  --plots strong_mpi_runtime strong_mpi hiding --out comparison_figures
```

`benchmark.jl` is a worker rather than a campaign launcher. Its interface is
`solver experiment nx ny ranks output.csv`; the launcher sets its backend,
thread count, MPI settings and timing protocol. A small local serial check,
using a fresh output filename, can also be run directly:

```bash
BENCHMARK_BACKEND=cpu USE_MPI=false STEPS=20 WARMUP_STEPS=5 \
  WARMUP_RUNS=1 REPEATS=4 \
  julia --project=. --startup-file=no -t 1 \
  benchmarks/benchmark.jl serial size 64 64 1 \
  benchmarks/runs/local_serial/samples.csv
python benchmarks/benchmark_data.py validate benchmarks/runs/local_serial/samples.csv
```

The worker appends samples, so use a fresh filename for each direct run.
For the complete flag lists:

```bash
python benchmarks/benchmark_data.py plan --help
bash benchmarks/suite.slurm --help
python benchmarks/plot.py --help
```

## Regenerate the retained figures

```bash
# All 13 comparisons, as PDF + PNG, including the README previews
python benchmarks/plot_results.py --replace

# One comparison in another directory
python benchmarks/plot_results.py --select gpu_hiding_gain --out my_figures
```

The default destination is `benchmarks/figures/`. `--group core` and
`--group analysis` select subsets; `--formats pdf` produces only vector PDFs.
The maintained `figures.json` is the recipe. A generated JSON records hashes,
filters, statistics and software versions; it is ignored by Git.

## Results

All retained performance samples use 200 timed steps, 20 warm-up steps, two
discarded warm-up runs and seven measured repetitions of the circular dam-break
case. Runtime plots show the median **milliseconds per timestep**; bands show
inclusive interquartile ranges (IQR), not confidence intervals. CPU and GPU
experiments use different resource configurations, so compare the labels and
grid sizes before comparing absolute times.

Strong speedup is `T(1) / T(p)` and strong efficiency is `speedup / p`.
Weak efficiency is `T(1) / T(p)` at fixed cells per worker. Normalized bands
hold the measured reference median fixed. Hiding-ON curves start from the
same measured one-worker OFF reference. Independent passes remain separate.

### CPU thread scaling

At 4096 x 4096, CPU v2 is the fastest of the three measured implementations.
It reaches **19.07 ms/step at 64 threads**; increasing to 72 threads gives
20.11 ms/step. Base and v1 reach 42.78 and 66.88 ms/step at 72 threads.
The curves flatten at high thread counts, so adding threads eventually gives
little or no improvement for this fixed grid.

[![CPU runtime versus threads at 4096 x 4096](figures/cpu_thread_runtime.png)](figures/cpu_thread_runtime.pdf)

### CPU MPI scaling

At 8192 x 8192 and **four threads per rank**, increasing MPI ranks reduces
runtime. At 256 ranks, CPU v2 takes **6.06 ms/step**, versus 8.48 for Base and
8.54 for v1. The horizontal axis counts ranks: the last point uses 1024 CPU
threads. This is a different grid/resource setup from the thread-scaling plot.

[![CPU MPI runtime at four threads per rank](figures/cpu_mpi_runtime.png)](figures/cpu_mpi_runtime.pdf)

### CPU hybrid layout

Keeping the total fixed at **288 CPU threads** on an 8064 x 8064 grid does
not fix performance: the rank/thread split matters. CPU v2's best measured
layout is **16 ranks x 18 threads**, at **18.73 ms/step**, compared with 23.74
for 72 x 4 and 22.44 for 4 x 72. The best split also differs between solvers.

[![CPU hybrid rank and thread layouts at fixed total resources](figures/cpu_hybrid_layout.png)](figures/cpu_hybrid_layout.pdf)

### GPU strong scaling

For Base on an 8192 x 8192 grid, both independent passes reach approximately
**3.25x speedup on four GPUs with hiding ON**, or **81% strong efficiency**.
Hiding OFF reaches about 3.06x. The close agreement between passes supports
repeatability for this allocation and protocol.

[![Base GPU strong speedup for two independent passes](figures/gpu_strong_speedup.png)](figures/gpu_strong_speedup.pdf)

### GPU absolute runtime

At four GPUs with hiding ON, Base takes **2.45 ms/step** and v1 takes
**2.65-2.66 ms/step**. At one GPU, Base stays near 7.96-7.98 ms/step while
v1 takes 20.87-21.41 ms/step in these strong-scaling passes. v1's larger
relative speedup starts from a slower reference; Base still has the lower
absolute runtime in the plotted comparisons.

[![Base and v1 GPU absolute runtime](figures/gpu_recheck_runtime.png)](figures/gpu_recheck_runtime.pdf)

### GPU weak scaling

With 4096 x 4096 cells per GPU, Base retains **89.9% weak efficiency on
16 GPUs with hiding ON**, versus 83.8% with hiding OFF. The global grid grows
with GPU count; this plot measures how well timestep cost stays constant as
total work increases.

[![Base GPU weak-scaling efficiency](figures/gpu_weak_efficiency.png)](figures/gpu_weak_efficiency.pdf)

### GPU size and throughput

In the one-GPU size sweep, Base throughput continues to rise to approximately
**8.43 billion cell updates/s at 8192 x 8192**. v1 falls from about 6.85 billion
at 4096 x 4096 to **3.94 billion** at 8192 x 8192. This is whole-timestep
throughput, including CFL computation; it does not measure memory bandwidth
or floating-point operation rate, and it does not identify the slowdown's cause.

[![GPU cell-update throughput across grid sizes](figures/gpu_size_throughput.png)](figures/gpu_size_throughput.pdf)

### Communication-hiding benefit

The gain is `100 * (1 - T_ON / T_OFF)` for matching configurations in the same
pass. On four GPUs, hiding reduces runtime by **5.6-5.8% for Base** and
**7.3-7.6% for v1**. The shaded ranges use OFF/ON IQR corner bounds; they are
descriptive ranges, not confidence intervals.

[![Runtime saved by communication hiding](figures/gpu_hiding_gain.png)](figures/gpu_hiding_gain.pdf)

### Repeat variability

The relative IQR is `100 * (Q75 - Q25) / median`. For one-GPU strong-scaling
references, v1 shows **3.3-6.3%** repeat IQR, compared with **0.02-0.08%** for
Base. This flags a less stable v1 baseline under the measured conditions;
seven repetitions within a pass do not quantify uncertainty across allocations.

[![Relative variability across repeated GPU measurements](figures/gpu_repeat_variability.png)](figures/gpu_repeat_variability.pdf)

### One-GPU reference consistency

Base's size-sweep and one-rank strong-scaling references remain close to
**7.96-7.98 ms/step**. In the original campaign, v1's corresponding values are
**17.01 and 23.08 ms/step**; later passes lie around **20.87-22.46 ms/step**.
The reference depends on campaign/experiment for v1. Its cause is unresolved,
so a large normalized speedup alone is insufficient evidence of a faster solver.

[![One-GPU baseline consistency across campaigns and experiments](figures/one_gpu_baseline_consistency.png)](figures/one_gpu_baseline_consistency.pdf)

### GPU node placement

These comparisons use four GPUs in total on an 8192 x 8192 grid with hiding
OFF. Base ranges from **2.56 to 2.74 ms/step** and v1 from **2.85 to 3.06**
across one, two and four nodes. The two-node measurements are slightly slower;
there is no monotonic runtime increase with node count in these samples.
Each placement came from a separate allocation, so its repeat IQR does not
establish a general placement ranking or an interconnect-bandwidth measurement.

[![Four-GPU runtime across one, two and four nodes](figures/gpu_node_placement.png)](figures/gpu_node_placement.pdf)

### GPU/MPI overlap on a large grid

The rank-0 timeline for 8192 x 8192 on four GPUs shows interior GPU kernels
running while the host is inside MPI halo calls when hiding is ON. This is
qualitative evidence of overlap and is consistent with the separately measured
timing benefit. The MPI lane records host-call intervals, not network-transfer
durations; the timeline itself cannot establish a speedup.

[![GPU and MPI timeline for the large grid](figures/halo_overlap.png)](figures/halo_overlap.pdf)

### GPU/MPI overlap on a small grid

For 1024 x 1024 on four GPUs, the selected cycle shows no observable overlap
between interior GPU work and MPI halo calls, while hiding introduces extra
kernel launches. Small local workloads leave less opportunity to hide
communication. These are representative cycles nearest each case's median,
not a measurement of all cycles or all ranks.

[![GPU and MPI timeline for the small grid](figures/halo_overlap_small.png)](figures/halo_overlap_small.pdf)

Both timeline captures reported driver 13.2 / tracing-library 12.9 compatibility
warnings and potentially missing events. Profiled runtimes are excluded from
all performance comparisons above.

## Retained data and checks

| CSV in `data/` | Used for |
| --- | --- |
| `cpu_scaling.csv` | CPU thread/MPI runtime, including measured serial references |
| `cpu_hybrid.csv` | Fixed-core-count CPU rank/thread layouts |
| `gpu_scaling.csv` | GPU size sweep, weak scaling and original baseline references |
| `gpu_pass_01.csv`, `gpu_pass_02.csv` | GPU strong scaling, runtime, hiding and variability |
| `gpu_placement_1_node.csv`, `gpu_placement_2_nodes.csv`, `gpu_placement_4_nodes.csv` | Four-GPU node placement |
| `gpu_timeline.csv` | The two qualitative overlap timelines |

The sample CSVs contain **4,242 repetitions of 606 configurations**. The ninth
CSV contains the selected timeline intervals. The repository retains the data
needed to reproduce the current plots; historical logs, telemetry, audits and
raw Nsight reports are outside this maintained dataset.

```bash
python -m unittest discover -s tests -p test_benchmarks.py -v
```
