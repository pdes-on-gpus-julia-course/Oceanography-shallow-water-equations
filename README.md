# Shallow-water simulation

Project for ETH Zürich's [PDE-on-GPU course](https://pde-on-gpu.vaw.ethz.ch/).
The model is 2D, with a staggered C-grid, upwind advection and explicit time stepping.
`src/ShallowWater2D.jl` contains the original serial solver.
`src/ShallowWater2D_xPU_MPI.jl` contains the parallel solver used by the case and benchmark scripts.
`src/ShallowWater2D_xPU_MPI_v1.jl` is the newer solver with a Cartesian 2D process grid.
`src/ShallowWater2D_CPU_v2.jl` is CPU-only and uses MPI.jl directly for its
Cartesian process grid and halo exchanges, without ImplicitGlobalGrid.
The CUDA mode of `src/ShallowWater2D_xPU_MPI_v1.jl` is the GPU v1 reference.
`src/ShallowWater2D_GPU_v2.jl` queues the separate averages, velocity, flux, depth
and surface kernels asynchronously on the current task's CUDA stream. Each step
synchronizes once before returning; MPI halo packing/unpacking remains synchronous
so device buffers are ready before MPI accesses them. Direct MPI.jl halo exchanges
require CUDA-aware MPI for neighboring ranks. Communication hiding is disabled.
ParallelStencil runs the same kernels on CPU threads or CUDA GPUs.
The base solver splits the domain into y-slabs.

From the project directory:

```bash
julia --project -e 'using Pkg; Pkg.resolve(); Pkg.instantiate()'
USE_GPU=false julia --project -t 4 scripts/dam_break.jl
USE_GPU=false julia --project -t 4 tests/runtests.jl
```

The other cases are `scripts/lake_rest.jl` and `scripts/planar_dam_break.jl`.
CairoMakie saves the animations in `videos/`.

The local `Manifest.toml` is ignored by Git. After updating the repository,
run the setup command above to align an older local manifest with Project.toml.
MPI and ImplicitGlobalGrid are required dependencies of both xPU/MPI solvers,
even when tests run with `--no-mpi`; that flag disables distributed execution.

## Tests

Run the runner corresponding to the solver being changed:

```bash
julia --project -t 4 tests/runtests.jl --cpu --no-mpi
julia --project -t 4 tests/runtests_v1.jl --cpu --no-mpi
julia --project -t 1 tests/runtests_v1.jl --cpu --mpi --ranks 4
julia --project -t 1 tests/runtests_v1.jl --cpu --mpi --ranks 4 --hide-communication
julia --project -t 4 tests/runtests_cpu_v2.jl --cpu --no-mpi
julia --project -t 2 tests/runtests_cpu_v2.jl --cpu --mpi --ranks 4
julia --project tests/runtests_gpu_v2.jl --no-mpi
julia --project tests/runtests_gpu_v2.jl --mpi --ranks 4
julia --project tests/runtests_v1.jl --help
```

These commands work in PowerShell and Bash. The runner invokes MPI.jl's launcher
automatically and preserves the active Julia project and threads per rank.
The CPU-only v2 runner also supports the shared regression and Stoker flags.
Its `--hide-communication` path is retained for compatibility; on the Threads
backend, launches and MPI halo exchanges complete synchronously.
The GPU_v2 runner defaults to CUDA. For development without a GPU, its `--cpu`
flag runs the same numerical and halo-packing kernels with a test-only CPU
backend substitution; this does not validate asynchronous CUDA execution or GPU-aware MPI.
`--gpu` selects CUDA; `--no-hide-communication` disables hiding explicitly.
Environment variables remain defaults for omitted flags. Under an existing
MPI/Slurm launcher no extra ranks are launched.

The flags are identical for `runtests.jl` and `runtests_v1.jl`. For example,
run either solver on a custom global regression grid with custom boundary widths:

```bash
julia --project -t 1 tests/runtests.jl --cpu --mpi --ranks 4 --hide-communication --nx 64 --ny 64 --steps 50 --boundary-width 4 4
julia --project -t 1 tests/runtests_v1.jl --cpu --mpi --ranks 4 --hide-communication --nx 64 --ny 64 --steps 50 --boundary-width 4 4
```

`--nx`, `--ny` and `--steps` customize the regression cases. Without grid flags,
the runner chooses its standard grids (including uneven blocks for v1).
Analytical Stoker defaults to 128 columns and final time 2; its row count
accommodates ranks and the selected boundary width.
`--boundary-width` defaults to the chosen solver's setting. The base solver
requires `ny` divisible by ranks; v1 distributes remainder cells in both directions.
The naive solver's standalone `tests/stoker_validation.jl` needs no backend/MPI flags.

For the extended Stoker validation, add `--stoker-full` to either runner:

```bash
julia --project -t 4 tests/runtests.jl --cpu --no-mpi --stoker-full
julia --project -t 4 tests/runtests_v1.jl --cpu --no-mpi --stoker-full
julia --project -t 1 tests/runtests_v1.jl --cpu --mpi --ranks 4 --stoker-full
```

This preserves the former xPU Stoker test: 255 columns, time 8, relative L1
errors normalized by the exact solution below 1% for depth and 3% for velocity,
volume drift below 1e-10 and transverse velocity below 1e-12 at every step.
All evolving fields must remain finite, depth must remain positive, and final
time must precede the arrival of the analytical waves at the walls.
Without MPI its grid is 255x255; with MPI, rows are rounded up as needed for
the base solver's equal slabs (255x256 on four ranks). Larger boundary widths
can require additional rows. `--nx`, `--ny` and `--steps` do not alter this preset.
Add `--verbose` for diagnostics every ten steps; final L1/Linf errors and maximum
invariant drift are printed automatically. Both presets reuse the same analytical
implementation in `tests/stoker_validation.jl`; there is no separate xPU copy.

Both runners check the analytical Stoker solution, lake at rest, positive finite
depth, volume conservation, walls, halos, gathering and agreement with the naive
solver. Shared checks live in `tests/support/`, so new versions can reuse them.
The serial reference is `src/ShallowWater2D.jl` itself.
`tests/stoker_validation.jl` remains runnable on its own for the original
naive-solver validation and exposes the analytical solution to both runners.
Numerical tests do not write videos.
With `--hide-communication`, both runners also check boundary-first flux
readiness using ParallelStencil's actual range splitter and the selected
CPU/GPU kernel. This shared check uses temporary buffers and leaves the
simulation state unchanged; no source parsing or scalar kernel copy is used.

## Performance measurements

The current CPU comparison of serial/base/v1/v2 is documented in
[the second benchmark suite](benchmarks/second_benchmarks/README.md).
Its preserved historical data is `benchmarks/second_benchmarks/results/5469044/samples.csv`, with
the current runtime, scaling and serial-relative figures in
`benchmarks/second_benchmarks/results/5469044/plots/`.
The Slurm launcher accepts flags for grids, solvers, scaling, resources and
communication hiding; every run starts independently in `results/JOB_ID/`.
Plotting is a separate command and needs only the CSV, including on a local PC.

`benchmarks/benchmark.jl` measures iteration time and effective throughput,
excluding ten warm-up steps and visualization. It writes a CSV when
`BENCHMARK_CSV` is set. `SOLVER_VERSION` selects `base` (default) or `v1`.
The solver versions are hypotheses about performance; measure before choosing.

```bash
SOLVER_VERSION=base BENCHMARK_CSV=benchmarks/base.csv julia --project -t 4 benchmarks/benchmark.jl
SOLVER_VERSION=v1 BENCHMARK_CSV=benchmarks/v1.csv julia --project -t 4 benchmarks/benchmark.jl
julia --project benchmarks/compare_benchmarks.jl benchmarks/base.csv benchmarks/v1.csv
```

`compare_benchmarks.jl` reports speedup between solvers with matching resources,
or speedup and efficiency relative to a one-worker baseline for scaling tests.
Historical `local_cpu*.csv` and `local_mpi2.csv` contain base-solver measurements.
The simulation scripts in `scripts/` are independent of these measurements:
`run_case.jl` drives the time loop, `parameters.jl` supplies defaults,
`initial_conditions.jl` initializes fields and `visualize.jl` writes animations.

See [parallelization notes](PARALLELIZATION_CHANGES.md) for GPU/MPI commands, tests and timings,
and [the numerical method](firstversion/explanation.md) for the discretization.

Daint GPU results, calculated from [benchmarks/gpu](benchmarks/gpu/) and
[benchmarks/gpu-large](benchmarks/gpu-large/), relative to one GPU at each size:

| Global grid | Steps | Run | Speedup | Efficiency |
| --- | ---: | --- | ---: | ---: |
| 1024×1024 | 100 | 1 GPU | 1.0000× | 100.00% |
| 1024×1024 | 100 | 4 GPUs, MPI | 0.5552× | 13.88% |
| 1024×1024 | 100 | 4 GPUs, MPI + hiding | 0.4875× | 12.19% |
| 8192×8192 | 300 | 1 GPU | 1.0000× | 100.00% |
| 8192×8192 | 300 | 4 GPUs, MPI | 3.0447× | 76.12% |
| 8192×8192 | 300 | 4 GPUs, MPI + hiding | 3.3298× | 83.25% |

The parallelization notes also contain the local CPU results and test status.
