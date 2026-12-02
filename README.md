# Shallow-water simulation

Project for ETH Zürich's [PDE-on-GPU course](https://pde-on-gpu.vaw.ethz.ch/).
The model is 2D, with a staggered C-grid, upwind advection and explicit time stepping.
Current solver versions:

| Selection | Source | Backend |
| --- | --- | --- |
| serial | src/ShallowWater2D.jl | Serial CPU reference |
| xpu / base | src/ShallowWater2D_xPU_MPI.jl | Threads or CUDA; MPI y-slabs |
| xpu_v1 / v1 | src/ShallowWater2D_xPU_MPI_v1.jl | Threads or CUDA; Cartesian MPI |
| cpu_v2 / cpu | src/ShallowWater2D_CPU_v2.jl | CPU only; direct MPI, fused/SIMD kernels |
| gpu_v2 / gpu | src/ShallowWater2D_GPU_v2.jl | Experimental CUDA solver; explicit selection only |
| xpu_v2 / v2 | src/ShallowWater2D_xPU_MPI_v2.jl | Retained for explicit selection; excluded from default campaigns |

GPU_v2 synchronizes before returning from each step. Its MPI path requires
CUDA-aware MPI. Hiding on CUDA uses separate streams. CPU hiding posts
nonblocking MPI transfers before computing the interior. Both require multiple ranks.
The case scripts currently load xpu/base. Tests and the current benchmark suite
select all versions explicitly without moving the existing directories.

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
MPI and ImplicitGlobalGrid are required dependencies of the xPU solvers,
even when tests run with `--no-mpi`; that flag disables distributed execution.

## Tests

All current versions use one shared command-line interface. Choose a solver
through the main runner or use the existing versioned entry points:

```bash
julia --project tests/runtests.jl --solver serial --cpu --no-mpi
julia --project -t 4 tests/runtests.jl --solver xpu --cpu --no-mpi
julia --project -t 4 tests/runtests.jl --solver xpu_v1 --cpu --no-mpi
julia --project -t 4 tests/runtests_cpu_v2.jl --cpu --no-mpi
julia --project -t 2 tests/runtests_cpu_v2.jl --cpu --mpi --ranks 4
julia --project tests/runtests_gpu_v2.jl --no-mpi
julia --project tests/runtests_gpu_v2.jl --mpi --ranks 4
julia --project tests/runtests_v1.jl --gpu --mpi --ranks 4 --hide-communication
julia --project tests/runtests.jl --help
```

These test commands work in PowerShell and Bash. MPI.jl's launcher is invoked
automatically when requested, preserving the project and threads per rank.
An existing Slurm/MPI launcher is reused. CUDA runs select the GPU before
allocating solver fields: use the scheduler-assigned device when only one is
visible, otherwise the node-local rank. Assign one GPU to each MPI rank.
On Daint use the GPU Slurm launchers or an equivalent allocation/uenv with
CUDA-aware MPI. For example, after entering the Julia uenv:

```bash
sbatch --account=pde-on-gpu-2026 --cpus-per-task=1 slurm/gpu.slurm tests/runtests_gpu_v2.jl
NY=256 sbatch --account=pde-on-gpu-2026 -n4 --ntasks-per-node=4 --cpus-per-task=1 slurm/mpi_gpu.slurm tests/runtests_gpu_v2.jl
```

The dedicated serial entry point is tests/runtests_serial.jl. The optional old
xPU_v2 entry point remains tests/runtests_v2.jl, or --solver xpu_v2.
No test campaign selects this version implicitly.

The numerical suites check lake at rest, planar/circular dam breaks, finite
positive depth, volume conservation, wall conditions and analytical Stoker.
Parallel versions also check CFL and field agreement with the actual serial
solver, halos/corners, shared faces and gathering. Cartesian solvers cover
uniform, uneven and small local blocks. Shared validation lives in tests/support/.
Numerical tests do not write videos.

--nx, --ny and --steps customize regression cases. --boundary-width BX BY sets
communication boundary widths. --hide-communication additionally checks that
boundary fluxes are ready using the actual ParallelStencil splitter.
GPU_v2 supports it on CUDA with multiple ranks. CPU_v2 and serial reject --gpu; serial also rejects MPI.

Add --stoker-full to any runner for the original 255-column, t=8 analytical
validation, including relative L1 limits of 1% for depth and 3% for velocity,
volume drift below 1e-10 and transverse velocity below 1e-12. The serial/no-MPI
preset is 255×255; MPI rows are rounded as needed. The quick preset uses 128
columns and t=2. Regression grid flags do not change these analytical presets.
--verbose prints Stoker progress. The analytical implementation remains shared
with tests/stoker_validation.jl, which can also run standalone for diagnostics.

For development without a GPU, --cpu on tests/runtests_gpu_v2.jl uses the same
numerical/packing kernels with a test-only backend substitution. This does not
validate CUDA execution, asynchronous stream ordering or CUDA-aware MPI.

## Performance measurements

Use [the current benchmark suite](benchmarks/second_benchmarks/README.md).
It preserves size sweeps, strong/weak scaling, serial-relative speedups, repeated
measurements and separate plotting. Solver selection is case-insensitive:

```bash
# CPU comparison; these solvers are also the default with --backend cpu.
sbatch --account=pde-on-gpu-2026 benchmarks/second_benchmarks/suite.slurm --backend cpu --solvers serial xpu xpu_v1 cpu_v2

# GPU comparison, with serial CPU baselines.
sbatch --account=pde-on-gpu-2026 --gpus-per-node=4 benchmarks/second_benchmarks/suite.slurm --backend gpu --solvers serial xpu xpu_v1 --experiments size strong_mpi weak_mpi --ranks 1 2 4 --serial-baseline

# Optional old xPU_v2, only when requested.
sbatch --account=pde-on-gpu-2026 benchmarks/second_benchmarks/suite.slurm --solvers xpu_v2
```

--backend cpu/gpu/both controls the xPU implementations. Serial and CPU_v2
always use CPU; GPU_v2 always uses CUDA. Default solvers follow the selected
backend; xPU_v2 and GPU_v2 require explicit selection. CUDA scaling uses one GPU per MPI rank; thread
sweeps are omitted for CUDA. Multi-rank sweeps support both hiding modes.
See the benchmark README for all selection flags, output paths and NUMA options.

Use `--output-dir PATH` to choose where a new run writes cases.tsv,
metadata.txt and samples.csv. The automatic destination is
benchmarks/second_benchmarks/results/runs/JOB_NAME-JOB_ID/. New CSVs include backend and GPU
count, keeping CPU/CUDA series separate. The plotter also reads historical CPU
CSVs and accepts --solvers and --backend filters. Plot separately on any PC:

```bash
python benchmarks/second_benchmarks/plot.py PATH_TO_RUN/samples.csv
```

The planner and launcher require no saved results. Plotting and CSV validation
require explicit input paths. `final_campaign.sh` preserves the exact historical
submission script; new benchmarks use `suite.slurm` with the desired flags.

The saved final campaign is organized by experiment under
[results/cpu](benchmarks/second_benchmarks/results/cpu/) and
[results/gpu](benchmarks/second_benchmarks/results/gpu/).
[Results and figure commands](benchmarks/second_benchmarks/results/README.md)
cover local thread scaling, strong/weak MPI scaling, hybrid layouts and node placement.
Measurement metadata, worker placement and diagnostics are consolidated in
[provenance.md](benchmarks/second_benchmarks/results/provenance.md).
GPU_v2 measurements remain available as experimental evidence; the main GPU
figures compare base and v1. The original first benchmark campaign is preserved
in [first_benchmarks](benchmarks/first_benchmarks/).

The simulation scripts remain independent: run_case.jl drives the loop,
parameters.jl supplies defaults, initial_conditions.jl initializes fields and
visualize.jl writes animations. See [the numerical method](firstversion/explanation.md)
and [historical parallelization notes](PARALLELIZATION_CHANGES.md).

Daint GPU results, calculated from [first_benchmarks/gpu](benchmarks/first_benchmarks/gpu/) and
[first_benchmarks/gpu-large](benchmarks/first_benchmarks/gpu-large/), relative to one GPU at each size:

| Global grid | Steps | Run | Speedup | Efficiency |
| --- | ---: | --- | ---: | ---: |
| 1024×1024 | 100 | 1 GPU | 1.0000× | 100.00% |
| 1024×1024 | 100 | 4 GPUs, MPI | 0.5552× | 13.88% |
| 1024×1024 | 100 | 4 GPUs, MPI + hiding | 0.4875× | 12.19% |
| 8192×8192 | 300 | 1 GPU | 1.0000× | 100.00% |
| 8192×8192 | 300 | 4 GPUs, MPI | 3.0447× | 76.12% |
| 8192×8192 | 300 | 4 GPUs, MPI + hiding | 3.3298× | 83.25% |

These GPU measurements concern the original xPU implementation; they do not
validate or benchmark the new GPU_v2 implementation.
