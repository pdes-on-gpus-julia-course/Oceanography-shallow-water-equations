# Running the tests

Run commands from the repository root after instantiating the Julia project.
The Julia suites test numerical correctness, and the Python suite tests
benchmark statistics and figure export. Tests do not create simulation videos
or measure production performance.

## Continuous integration

The [GitHub Actions workflow](../.github/workflows/ci.yml) runs on pushes and
pull requests. The Python job tests benchmark statistics and renders both archived Stoker datasets.
The Base job runs the circular dam break on a 32 × 32 CPU grid with recording
disabled. Each Julia job runs the quick and full
Stoker Julia suites for every solver on CPU. Four-rank MPI checks run for all
nonserial solvers; Base, v1 and CPU v2 also test communication hiding on a
32 x 32 global grid. The GPU v2 CPU run checks its kernels only. GitHub's
standard runners have no CUDA device, so run the GPU suites below on GPU
hardware when changing CUDA or GPU-aware MPI behavior.

## Start with CPU tests

```bash
# Serial reference
julia --project=. tests/runtests.jl --solver serial --cpu --no-mpi

# The two xPU versions on CPU threads
julia --project=. -t 4 tests/runtests.jl --solver xpu --cpu --no-mpi
julia --project=. -t 4 tests/runtests.jl --solver xpu_v1 --cpu --no-mpi

# CPU-specialized implementation
julia --project=. -t 4 tests/runtests.jl --solver cpu_v2 --cpu --no-mpi
```

The same commands work in Bash and PowerShell. `--cpu`/`--gpu` and MPI flags
explicitly override the legacy environment-variable defaults. Julia's `-t`
option is the number of **threads per MPI rank**.

For a short development regression run:

```bash
julia --project=. -t 2 tests/runtests.jl \
  --solver xpu_v1 --cpu --no-mpi --nx 32 --ny 24 --steps 10
```

The grid and step flags affect the regression cases; they do not change the
separate analytical Stoker preset. The line continuation above is Bash syntax;
in PowerShell write the command on one line.

## MPI tests

```bash
julia --project=. -t 2 tests/runtests.jl \
  --solver cpu_v2 --cpu --mpi --ranks 4
julia --project=. -t 2 tests/runtests.jl \
  --solver xpu_v1 --cpu --mpi --ranks 4 --hide-communication
```

The runner invokes MPI.jl's launcher automatically when needed, preserving the
project and threads per rank. Under `srun` or an existing MPI launcher it reuses
the existing ranks instead of recursively spawning workers. An MPI library and
the repository's MPI/ImplicitGlobalGrid dependencies are still needed by the
parallel solvers when `--no-mpi` selects local execution.

Base uses y-slabs; Cartesian versions exercise both x and y boundaries.
Automatic regression grids cover uniform, uneven and small local blocks where
supported. Explicit global grids must fit the selected decomposition. Hiding
requires multiple ranks, boundary widths that cover the outgoing face values,
and a nonempty independent interior. `--boundary-width BX BY` overrides those
widths; leave the defaults unless testing a specific split.

## CUDA tests

For one visible GPU:

```bash
julia --project=. tests/runtests.jl --solver xpu_v1 --gpu --no-mpi
julia --project=. tests/runtests.jl --solver gpu_v2 --gpu --no-mpi
```

For Daint, use the provided launchers and assign one GPU per MPI rank:

```bash
sbatch --account=pde-on-gpu-2026 --cpus-per-task=1 \
  slurm/gpu.slurm tests/runtests_v1.jl

sbatch --account=pde-on-gpu-2026 --nodes=1 --ntasks=4 \
  --ntasks-per-node=4 --cpus-per-task=1 \
  slurm/mpi_gpu.slurm tests/runtests_v1.jl --hide-communication
```

Use `tests/runtests_gpu_v2.jl` in those commands to test the experimental CUDA
implementation. Real multi-GPU execution requires CUDA-aware MPI. Device
selection happens before allocating fields: use the sole scheduler-visible
GPU when one is exposed, otherwise the node-local rank selects the device.

`--cpu` with `--solver gpu_v2` is a development-only backend substitution that
checks the numerical and packing kernels. It does **not** validate actual CUDA
execution, asynchronous stream ordering or GPU-aware MPI, and GPU v2 hiding
tests require CUDA. `serial` and `cpu_v2` reject `--gpu`; serial also rejects
MPI and hiding.

## What is checked

| Checks | Purpose |
| --- | --- |
| Lake at rest, circular and planar dam breaks | Equilibrium and evolving physical cases |
| Finite fields, positive depth and volume drift | Physical/numerical integrity |
| Zero normal wall velocity and discharge | Impermeable boundaries |
| CFL and physical fields versus the actual serial solver | Agreement between implementations at each regression step |
| Poisoned halos/corners, shared staggered faces and gathered global fields | Distributed indexing and communication correctness |
| Signed-flow boundary/interior split when hiding is enabled | Outgoing fluxes are ready before communication; split work matches a full launch |
| Analytical Stoker solution | Error against an independent analytical profile |

The regression checks use tight floating-point tolerances rather than demanding
bitwise equality. Optimized implementations may change workspace layout;
physical-field comparisons still run. The parallel regression suites use
field tolerances around `atol=2e-12`, `rtol=2e-11` and volume drift below
`2e-12`; the analytical presets have separate acceptance criteria.

## Quick and full Stoker checks

Every numerical runner includes a quick planar Stoker check at `nx=128`, `t=2`.
The quick preset bounds normalized domain-mean depth/velocity errors at
0.05/0.08. For the original extended analytical check:

```bash
julia --project=. tests/runtests.jl --solver serial --cpu --no-mpi --stoker-full
julia --project=. -t 4 tests/runtests.jl \
  --solver xpu_v1 --cpu --no-mpi --stoker-full --verbose
```

The full preset uses `nx=255`, `t=8`, relative L1 limits of **1% for depth**
and **3% for x-velocity**, volume drift below `1e-10` and transverse velocity
below `1e-12`. The serial grid is 255 x 255; parallel transverse dimensions
are adjusted to the decomposition. `--verbose` prints progress. The shared
analytical implementation can also run standalone:

```bash
julia --project=. tests/stoker_validation.jl
```

These fixed acceptance tests are different from the
[mesh-refinement study](../numerical_validation/README.md), which records error
and observed order across multiple resolutions at a common physical time.

## Python benchmark checks

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -p test_benchmarks.py -v
```

The 13 checks cover matched references, independent passes, normalization,
hiding gains, variability-related data selection, incomplete/duplicate samples,
profiled-sample exclusion, vector PDF export and clipped labels. They use the
retained benchmark CSVs and temporary output directories; no Julia, Slurm or
GPU is needed.

## Entry points and options

`runtests.jl --solver NAME` is the general entry point. The thin versioned
entry points `runtests_serial.jl`, `runtests_v1.jl`, `runtests_cpu_v2.jl` and
`runtests_gpu_v2.jl` choose the corresponding default solver and accept the
same flags. Their CLI and numerical checks live in `support/`.

```bash
julia --project=. tests/runtests.jl --help
```

A failed Julia testset or Python unittest exits with a nonzero status. Passing
CPU tests cannot establish CUDA or MPI transport correctness; run the matching
backend/decomposition suite on the intended hardware as well.
