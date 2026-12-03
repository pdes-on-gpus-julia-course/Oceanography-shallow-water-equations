# Shallow-water simulation

Project for ETH ZÃ¼rich's [PDE-on-GPU course](https://pde-on-gpu.vaw.ethz.ch/).
The model is 2D, with a staggered C-grid, upwind advection and explicit time stepping.
Current solver versions:

| Selection | Source | Backend |
| --- | --- | --- |
| serial | src/ShallowWater2D.jl | Serial CPU reference |
| xpu / base | src/ShallowWater2D_xPU_MPI.jl | Threads or CUDA; MPI y-slabs |
| xpu_v1 / v1 | src/ShallowWater2D_xPU_MPI_v1.jl | Threads or CUDA; Cartesian MPI |
| cpu_v2 / cpu | src/ShallowWater2D_CPU_v2.jl | CPU only; Cartesian x/y decomposition, direct MPI, fused/SIMD kernels |
| gpu_v2 / gpu | src/ShallowWater2D_GPU_v2.jl | Experimental CUDA solver; explicit selection only |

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

The dedicated serial entry point is tests/runtests_serial.jl.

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
preset is 255Ã—255; MPI rows are rounded as needed. The quick preset uses 128
columns and t=2. Regression grid flags do not change these analytical presets.
--verbose prints Stoker progress. The analytical implementation remains shared
with tests/stoker_validation.jl, which can also run standalone for diagnostics.

For development without a GPU, --cpu on tests/runtests_gpu_v2.jl uses the same
numerical/packing kernels with a test-only backend substitution. This does not
validate CUDA execution, asynchronous stream ordering or CUDA-aware MPI.

## Performance measurements

Start with [the benchmark overview](benchmarks/second_benchmarks/README.md).
The [scientific figure index](benchmarks/second_benchmarks/results/figures/README.md)
contains six main figures and seven complementary analyses, as individual vector
PDFs with embedded fonts and reproducible source statistics:

```bash
python benchmarks/second_benchmarks/plot_results.py --replace
```

The selected GPU recheck confirms 3.25x strong speedup on four GPUs for base
at 8192 squared, with about 81% efficiency and a 5.6-5.8% benefit from hiding.
The retained weak-scaling campaign reaches about 90% efficiency on 16 GPUs
with 4096 squared cells per GPU and hiding enabled. v1's slow one-GPU baseline
is documented separately; its superlinear speedup is not attributed to a cause.

Original CPU/GPU sample CSVs, both GPU recheck passes, logs, telemetry and the
16 original Nsight reports remain directly accessible under
[benchmark results](benchmarks/second_benchmarks/results/).
[Running and reproducing benchmarks](benchmarks/second_benchmarks/docs/RUNNING.md)
describes custom campaigns, the GPU diagnostic modes and optional report export.

The simulation scripts remain independent: run_case.jl drives the loop,
parameters.jl supplies defaults, initial_conditions.jl initializes fields and
visualize.jl writes animations. See [the numerical method](firstversion/explanation.md)
and [historical parallelization notes](PARALLELIZATION_CHANGES.md).



# Numerical method

The solver uses a staggered Arakawa C-grid. Water depth `h`, bed elevation `B`
and surface elevation `ζ = h + B` are stored at cell centres. Velocities `Vx, Vy`
and discharges `qx, qy` are stored on the cell faces.

The shallow-water equations are

$$
\partial_t h + \nabla\cdot\mathbf q = 0,
\qquad
\partial_t\mathbf q + \nabla\cdot(\mathbf q\otimes\mathbf V)
= -gh\nabla\zeta.
$$

Using `q = hV` and continuity gives, for positive depth,

$$
\partial_t\mathbf V + (\mathbf V\cdot\nabla)\mathbf V = -g\nabla\zeta.
$$

Each time step has three parts:

1. Average depth to faces and discharge to centres/vertices. Compute velocity differences
   from the old state. For example, the x-advection term in the x-momentum equation is

   $$
   A_{xx}=\frac{\max(q_{xc,L},0)(V_{x,i}-V_{x,i-1})
   +\min(q_{xc,R},0)(V_{x,i+1}-V_{x,i})}{h_x\Delta x}.
   $$

   The other advection terms use the same upwind rule. Update the interior velocities
   with forward Euler, including the surface-gradient term `g∇ζ`.
2. Compute discharge from the new velocity and old depth. At an x-face,
   `qx = max(Vx, 0)*hL + min(Vx, 0)*hR`; the y-face formula is analogous.
3. Update depth from the face-flux divergence, then set `ζ = h + B`:

   $$
   h_{i,j}^{n+1}=h_{i,j}^n-\Delta t\left[
   \frac{q_{x,i+1/2,j}-q_{x,i-1/2,j}}{\Delta x}
   +\frac{q_{y,i,j+1/2}-q_{y,i,j-1/2}}{\Delta y}\right].
   $$

Normal velocity and discharge stay zero at the walls. Tangential velocity differences
at the walls are also kept zero, as in the original implementation.
The CFL step uses `c = sqrt(g*maximum(h))` and the maximum component velocities.
There is no wetting/drying treatment or positivity limiter.
