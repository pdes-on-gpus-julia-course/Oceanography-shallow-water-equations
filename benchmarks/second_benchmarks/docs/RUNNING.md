# Running and reproducing benchmarks

Run commands from the repository root. Use the instantiated Julia project and
Daint Julia uenv already used by this repository. Measurements use Grace-Hopper
nodes; plotting only requires Python and Matplotlib.

## Dependencies and figure collections

Install the repository's Python dependencies in the environment used by the
launcher (`python -m pip install -r requirements.txt`). Planning and CSV
validation use the standard library; automatic plotting also needs Matplotlib.
Set `BENCHMARK_PYTHON=/path/to/python` to choose that environment explicitly.
Use the instantiated Julia project for measurements.

```bash
# Six core PDFs plus seven exploratory comparisons from retained results
python benchmarks/second_benchmarks/plot_results.py --replace

# Rebuild only the main figures in a new destination
python benchmarks/second_benchmarks/plot_results.py --group core --out main_figures

# Select one figure, or supply a custom declarative collection
python benchmarks/second_benchmarks/plot_results.py --select gpu_hiding_gain --out selected_figures
python benchmarks/second_benchmarks/plot_results.py --config my_collection.json --out my_figures
```

Default output: `benchmarks/second_benchmarks/results/figures/{core,analysis}`.
Each figure is an individual vector PDF at 7.2 x 4.5 inches with embedded
TrueType fonts. No automatic tight cropping changes the page dimensions.
Constrained layout and visible-text bounds checks protect margins. Add
`--formats pdf png svg` only when those additional formats are needed.
`--replace` replaces selected filenames; unrelated files are left alone.

`figures.json` beside the scripts describes a collection using `datasets`
(named paths, labels and optional node counts) and `figures` (ID, group, plot,
datasets, filters and scientific question). Paths are relative to that config.
Adding another retained comparison usually only requires another recipe.
The output index records source/config/code SHA-256 hashes, software versions,
filters and plotted statistics. Rebuilding with the same data and software
produces the same PDF bytes; exact rendering across library versions can differ.

## Regenerate or explore any campaign

The general renderer validates every repetition before plotting:

```bash
python benchmarks/second_benchmarks/plot.py \
  benchmarks/second_benchmarks/results/gpu/scaling/samples.csv \
  --solvers xpu xpu_v1 --plots weak --out other_figures

# Named datasets keep independent passes separate, including their references
python benchmarks/second_benchmarks/plot.py \
  --dataset pass1=benchmarks/second_benchmarks/results/recheck/pass-01.csv \
  --dataset pass2=benchmarks/second_benchmarks/results/recheck/pass-02.csv \
  --solvers base --plots strong_mpi strong_mpi_runtime hiding \
  --grids 8192x8192 --out recheck_figures
```

`--plots all` (default) produces applicable size, strong and weak plots, including
runtime, normalized scaling/efficiency and whole-timestep cell throughput.
Short selectors include `strong`, `weak`, `runtime`, `efficiency`, `throughput`
and `serial`. Individual names appear in `plot.py --help`.
Additional comparisons are `hiding`, `variability`, `baseline`, `hybrid`,
`placement` and `timeline`. A timeline requires `--timeline CSV`; placement
requires named datasets and explicit counts, e.g. `--nodes node1=1 node2=2`.
Serial speedups require measured serial rows in the inputs or `--serial-csv CSV`.

Filter using `--backend`, `--solvers`, `--grids NxM`, `--base-grids NxM`,
`--ranks`, `--threads`, `--threads-per-rank`, `--experiments` and
`--hide-communication off/on/both`. One-worker OFF references are retained when
selecting ON. Speedups use the same experiment, protocol, physics and dataset;
a size reference never silently replaces a missing strong-scaling reference.
Unavailable normalized comparisons are omitted; a request with no applicable
figures fails clearly.

`--also CSV ...` joins disjoint configurations from one timing protocol;
duplicate or incomplete sample sets fail validation. Use separate `--dataset`
arguments for independent passes instead. Every plotted protocol/physics group
must have an unambiguous output name: filter separate protocols explicitly.
Instrumented `profiled_samples.csv` files are rejected for performance plots.

## Plan and run a custom campaign

`benchmark_data.py` plans configurations; `suite.slurm` checks allocated
resources and runs `benchmark.jl` once per configuration. CUDA uses one GPU
per MPI rank. Use explicit solvers, grids and worker counts to keep the job
small. Planning needs neither Julia nor Slurm:

```bash
python benchmarks/second_benchmarks/benchmark_data.py plan --backend gpu --solvers xpu xpu_v1 --experiments strong_mpi --strong-nx 8192 --ranks 1 2 4 --hide-communication both --repeats 7 --dry-run
```

A matching submission on Daint:

```bash
sbatch --uenv-passthrough=ignore --account=pde-on-gpu-2026 --gpus-per-node=4 \
  benchmarks/second_benchmarks/suite.slurm \
  --backend gpu --solvers xpu xpu_v1 --experiments strong_mpi \
  --strong-nx 8192 --ranks 1 2 4 --hide-communication both --repeats 7
```

Slurm allocation flags go before the script; benchmark flags go after it.
The default output is a new `results/runs/JOB_NAME-JOB_ID/` directory.
Use `--output-dir PATH` for a new destination. Existing directories are never
reused. Each completed pass is CSV-validated and automatically exported as individual
standard PDF figures in `PASS/figures/`. Use `--plots strong_mpi_runtime
strong_mpi` to select plots, `--plot-formats pdf png` for extra formats, or
`--no-plots` to run measurements only. Plot flags and dependencies are checked
before Julia starts. Instrumented runs skip performance plotting.

`MEASUREMENTS_COMPLETE` means that pass's samples validated. The final `COMPLETE`
marker means all requested measurements and plots succeeded. If plotting fails,
validated raw samples remain available: fix the plotting environment and rerun
`plot.py` on those samples. Do not rerun the benchmark to repair a plot.

The default whole suite is selected with `--experiments all` (or by omitting
the flag); inspect its plan and allocate sufficient resources before submitting.
`--backend both` selects CPU and CUDA workloads. Invalid decompositions are
rejected unless `--skip-invalid` is explicitly requested. Rectangular grids
use `--nx ... --ny ...`, paired by default or combined with `--grid-mode product`.

Find all options and validate a retained pass:

```bash
python benchmarks/second_benchmarks/benchmark_data.py plan --help
python benchmarks/second_benchmarks/benchmark_data.py validate benchmarks/second_benchmarks/results/recheck/pass-01.csv
```

Important selections:

| Option | Purpose |
| --- | --- |
| `--backend cpu/gpu/both` | Choose execution backend |
| `--solvers serial xpu xpu_v1 cpu_v2` | Choose solver versions; GPU_v2 requires explicit selection |
| `--experiments size strong_threads weak_threads strong_mpi weak_mpi` | Choose experiment families |
| `--nx`, `--strong-nx`, `--weak-nx` | Size grids, strong grids and weak base grids |
| `--threads`, `--ranks`, `--threads-per-rank` | Choose resource counts |
| `--hide-communication off/on/both` | Compare overlap modes; one rank is always OFF |
| `--steps`, `--warmup-steps`, `--warmup-runs`, `--repeats` | Set timing protocol |
| `--serial-baseline` | Add matched serial reference measurements |
| `--uenv`, `--view` | Choose the worker environment; defaults remain `julia/26.3:v1`, `juliaup` |

## GPU diagnostic modes

The convenience launcher reserves one exclusive node with four GPUs:

```bash
bash benchmarks/second_benchmarks/gpu_recheck.slurm timings --dry-run
bash benchmarks/second_benchmarks/gpu_recheck.slurm profiles --dry-run

sbatch --uenv-passthrough=ignore --account=pde-on-gpu-2026 \
  benchmarks/second_benchmarks/gpu_recheck.slurm timings
```

`timings` measures base and v1 at 8192 squared: size and strong sweeps on 1, 2
and 4 GPUs, with hiding OFF/ON where applicable. It executes two passes in one
allocation, reversing the second plan. Each pass has its own CSV and repeated
sample numbers; do not concatenate them. The protocol is 200 timed steps,
20 warm-up steps, two discarded runs and seven measured repeats.

`profile-check` captures one small-grid OFF configuration on four ranks.
`profiles` captures base at 1024 and 8192 squared, hiding OFF/ON, four ranks:

```bash
sbatch --uenv-passthrough=ignore --account=pde-on-gpu-2026 --time=00:30:00 \
  benchmarks/second_benchmarks/gpu_recheck.slurm profile-check

sbatch --uenv-passthrough=ignore --account=pde-on-gpu-2026 \
  benchmarks/second_benchmarks/gpu_recheck.slurm profiles
```

Future outputs go to ignored `results/runs/timings/JOB_ID`,
`results/runs/profile-check/JOB_ID` and `results/runs/profiles/JOB_ID`.
Require a successful check before submitting profiles. Finish jobs before
updating their checkout, because later workers load source files again.

## GPU diagnostics and Nsight

`tools/gpu_diagnostics.sh` records device state and one-second telemetry.
`tools/profile_gpu.sh` discovers the libcrypto loaded by an ordinary Julia/MPI
process in the same uenv, then prepends it only to the profiled Julia child's
LD_PRELOAD, preserving Nsight's injection libraries. This resolves the OpenSSL
loader conflict observed in the first profiling attempt. It logs the selected
library and its hash. Ordinary timing workers keep their original environment.

| Variable | Purpose |
| --- | --- |
| `SWE_GPU_DIAGNOSTICS=1` | Save GPU state and telemetry |
| `SWE_TRACE_GPU=1` | Run under Nsight; write `profiled_samples.csv` and a PROFILED marker |
| `SWE_PROFILE_SAMPLE=N` | Capture measured repetition N after warm-up; default 1 |
| `SWE_NSYS=PATH` | Use a particular Nsight Systems executable inside the worker uenv |
| `SWE_PROFILE_LIBCRYPTO=PATH` | Override the library selected by the unprofiled probe |
| `SWE_PASSES=N` | Repeat a plan, reversing even passes |
| `SWE_NUMA=1` | Bind each worker within one NUMA domain |
| `SWE_RANKS_PER_NODE=N`, `SWE_FIXED_NODES=N` | Control worker placement |

`CUDA.@profile external=true` delimits one measured repetition using
`--capture-range=cudaProfilerApi --capture-range-end=stop --kill=none`.
Warm-up, GC and post-step physical diagnostics are outside capture. The
profiled window includes CFL computation and completed GPU work.
`--cuda-event-trace=false` avoids additional device-side event tracing that
can disturb stream overlap. All timings from a profiled process are excluded
from the production speedup figures.

The retained profiles have a driver/tracing-version warning, recorded in
`results/profiling/warnings.csv`. Inspect all ranks when explaining waits.
Host MPI-call overlap is evidence of concurrency, not a bandwidth estimate.

## Rebuild compact profiling tables

The 16 original reports are directly accessible in `results/profiling/reports`.
To export them and recreate the three compact CSVs, use an installed Nsight
Systems CLI:

```bash
python benchmarks/second_benchmarks/tools/analyze_profiles.py
```

Use `--nsys PATH` if it is not on PATH. Generated SQLite exports stay in ignored
`results/.cache/profiles`. The ordinary figure collection build uses the retained
CSV tables and does not require this export step or Nsight installation.

## Validation and extension

```bash
python -m unittest discover -s benchmarks/second_benchmarks/tests -v
```

Regression checks cover independent pass references, exact one-worker
normalization, paired hiding gains, rectangular sweeps, incomplete/duplicate
repetitions, profiled-run exclusion, embedded vector fonts and clipping guards.
The local workflow was also exercised with real Julia serial measurements at
32 and 64 squared, CSV validation and automatic PDF exports, with scheduler
and Grace hardware probes replaced by fixtures. This does not validate a new
Slurm allocation, CUDA execution or MPI transport on Daint.

For a new experiment, extend planning/validation in `benchmark_data.py` and the
measurement interface only where needed; analysis consumes validated summaries.
For a new metric, add it to the general renderer with units and an explicit
reference rule. Keep source selection in collection JSON and shared typography
in `scripts/plot_style.py`. Solver implementations are independent of plotting.
