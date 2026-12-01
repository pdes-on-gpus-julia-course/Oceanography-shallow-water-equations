# Parallelization notes

Historical notes for the original xPU/base implementation. For current solver
selection, tests and CPU/GPU benchmark commands, see [README.md](README.md) and
[the current suite](benchmarks/second_benchmarks/README.md). In historical CSVs,
v2 means xPU_v2; CPU_v2 and GPU_v2 are separate current implementations.
The benchmark and launcher examples below describe the earlier workflow.

Current layout: `tests/runtests.jl` validates the base solver and
`tests/runtests_v1.jl` validates v1. Both run analytical Stoker, lake-at-rest,
conservation, halo and serial-equivalence checks through `tests/support/`.
The serial reference is the actual `src/ShallowWater2D.jl`; no duplicate is stored.
Benchmark tools now live in `benchmarks/` and accept `SOLVER_VERSION=base|v1`.
The measurements and local validation results below describe the original branch.

The code follows [lecture 6](https://pde-on-gpu.vaw.ethz.ch/part2_solving_pdes_on_gpus/lecture06/)
and [lecture 8](https://pde-on-gpu.vaw.ethz.ch/part3_multi_gpu_computing/lecture08/).
The model is 2D. The equations, upwind discretization, CFL condition and wall conditions are unchanged.

## Files

- `Project.toml`: CUDA, ParallelStencil, MPI and ImplicitGlobalGrid dependencies.
- `src/ShallowWater2D.jl`: original serial solver, restored from the saved reference.
- `src/ShallowWater2D_xPU_MPI.jl`: parallel solver with Threads/CUDA, MPI, halos and communication hiding.
- `scripts/initial_conditions.jl`: initialize on the CPU and copy to the selected backend.
- `scripts/run_case.jl`: MPI diagnostics and plotting on rank 0.
- `scripts/parameters.jl`: the original defaults, moved out of `run_case.jl`.
- `benchmarks/benchmark.jl`, `benchmarks/compare_benchmarks.jl`: timings, CSV output and scaling comparisons.
- `tests/stoker_validation.jl`: analytical Stoker solution and standalone naive-solver validation.
- `tests/runtests.jl`, `tests/runtests_v1.jl`: version-specific numerical checks.
- `slurm/cpu.slurm`, `slurm/gpu.slurm`, `slurm/mpi_gpu.slurm`, `slurm/benchmark.slurm`: Daint jobs.
- `benchmarks/local_cpu1.csv`, `benchmarks/local_cpu4.csv`, `benchmarks/local_mpi2.csv`: measured results.
- `README.md`, `firstversion/explanation.md`, `PARALLELIZATION_CHANGES.md`: project notes.

The case and benchmark scripts load `ShallowWater2D_xPU_MPI`. The original Stoker test still loads
the serial `ShallowWater2D.jl`. Case entry points and `scripts/visualize.jl` are unchanged.

## Kernels and MPI

`USE_GPU` is a constant read from the environment. The `@static` branches initialize
ParallelStencil with `CUDA` or `Threads`, `Float64` and two dimensions. Arrays use `@zeros`.
Restart Julia when switching backend. Bounds checks are enabled.

All numerical kernels use `@parallel_indices (ix, iy)` and launch with `@parallel`:

- `compute_averages!`: face depths, discharge averages and old velocity differences.
- `update_Vx!`, `update_Vy!`: momentum update.
- `update_q!`: upwind discharge using the new velocity and old depth.
- `update_h!`: conservative depth update.
- `update_surface!`: `ζ = h + B`.

These stages stay separate because later stages need completed values from the earlier ones.

For `P` MPI processes, the process grid is `(1, P, 1)`. Each slab keeps the full x extent
and owns `m = p.ny/P` rows, plus one ghost row on each side. This keeps exchanged rows contiguous.
`p.nx, p.ny` always mean the global physical resolution; `ny` must be divisible by `P` and `m >= 2`.
The original default `ny=255` therefore needs changing for two or four processes.

`init_global_grid(nx, m+2, 1; ...)` sets up the grid with `select_device=false` for Daint.
Spacing is `dx = lx/nx_g()` and `dy = ly/(ny_g()-2)`: the extra two global rows are exterior ghosts.
Local coordinates are slices of the original global ranges. Only the outer ranks apply the y-wall conditions.

Cell fields overlap by two rows. Normal y-face fields `Vy, qy` overlap by three;
both neighbours compute their shared face, and exchange one ghost face.
The CFL maxima use `MPI.Allreduce` so all ranks take the same step.
Volume counts owned cells only. `finalize_grid` calls `finalize_global_grid`.

The halo order is:

1. After initialization, exchange `h, Vx, Vy, qx, qy` and rebuild `ζ`.
2. Compute averages, update velocity and reconstruct discharge.
3. Exchange `qx, qy, Vx, Vy`.
4. Update depth, exchange `h`, then rebuild `ζ`, including its halos.

`B` is static and initialized consistently on overlaps. Temporary arrays are recomputed locally.
Neither needs a halo exchange.

With `HIDE_COMMUNICATION=true`, `@hide_communication (8, 2)` wraps the discharge/exchange
and depth/exchange stages separately. The discharge launch maps `iy` to y-face `iy+1`,
so the boundary region contains every send row. A test checks this boundary-first ordering.
Hidden launches include a third range `1:1` because ParallelStencil's GPU splitter expects
three range entries. Arrays and kernels remain 2D. The CPU test also calls that splitter directly.
The whole timestep cannot be wrapped together because its stages depend on each other.
The current CPU path computes the boundary, posts nonblocking MPI and polls during interior computation. `(8, 2)` has not been tuned.
Benchmark overrides are `BW_X, BW_Y`; widths must be at least `(1, 2)` and leave a nonempty interior.

For plotting, only rank 0 writes the video. Initial plotting gathers `B, ζ`; frames gather
`ζ, Vx, Vy` to CPU arrays. A final barrier waits for encoding to finish. Visualization is outside benchmarks.

## Tests and timings

The regression test compares lake rest, both dam breaks and a case with signed velocities
against the saved serial solver, for up to 50 steps. It checks CFL steps, fields, halos,
shared faces, walls, positive finite depth, volume, gathering and lake rest.
The field tolerance is `2e-12 + 2e-11*maximum(abs, reference_row)`;
relative volume drift must stay below `2e-12`.
The tolerances allow accumulated Float64 rounding differences over 50 steps.

Local checks on 20 November 2026 passed with 1/4 CPU threads and 1/2/4 MPI processes,
including the CPU communication-hiding path. Maximum field difference was `0.0`.
Single-process and MPI video checks passed. The original Stoker test completed to `t=8`.
Daint GPU timings are recorded below; the full GPU regression-test outcome has not been recorded here.

Timings exclude the first ten warm-up steps, synchronize the GPU, and use the slowest MPI rank.
They include CFL reductions and halo exchange. The benchmark counts stored evolving fields
`h, ζ, Vx, Vy, qx, qy` as read/write and static `B` as read:

```text
Nc = nx*ny
Nf = (nx+1)*ny + nx*(ny+1)
Neff = 2*(2*Nc + 2*Nf) + Nc
A_eff = Neff*sizeof(Float64)/1e9
t_it = max_rank(timed_seconds)/(NT-10)
T_eff = A_eff/t_it
speedup = t_it_baseline/t_it_parallel
efficiency = speedup/workers
```

`T_eff` is global effective GB/s; it excludes temporary traffic and communication bytes.
`total_s` includes warm-up and first-call compilation inside the solver loop, but excludes startup and I/O.
For CPU scaling, workers = ranks × threads; for GPU scaling, workers = GPUs.
Keep `NX, NY, NT` fixed for strong scaling. Weak scaling keeps `NX, NY/P` fixed;
with fixed domain lengths this changes the y-resolution and CFL step.

Local example: i7-8650U, Julia 1.12.7, global `512x512`, 100 steps. These are single samples.

| Run | t_it (ms) | T_eff (GB/s) | Total (s) | Speedup | Efficiency |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 CPU thread | 31.1123 | 0.8773 | 5.6306 | 1.0000 | 1.0000 |
| 4 CPU threads | 10.8129 | 2.5244 | 3.7174 | 2.8773 | 0.7193 |
| 2 MPI ranks, 1 thread each | 16.2033 | 1.6846 | 6.5045 | 1.9201 | 0.9601 |

All three reached the same physical time and reported zero volume drift. Raw values are in `benchmarks/`.

Daint GPU results from the repository CSVs. Each table uses a single-GPU baseline
with the same global grid and step count. `T_eff` is aggregate effective throughput.

Global `1024x1024`, 100 steps: [benchmarks/gpu](benchmarks/gpu/).

| Run | t_it (ms) | T_eff (GB/s) | Total (s) | Speedup | Efficiency |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 GPU | 0.3399 | 321.0319 | 3.6954 | 1.0000× | 100.00% |
| 4 GPUs, MPI | 0.6122 | 178.2385 | 4.5105 | 0.5552× | 13.88% |
| 4 GPUs, MPI + hiding | 0.6972 | 156.5046 | 4.7730 | 0.4875× | 12.19% |

Global `8192x8192`, 300 steps: [benchmarks/gpu-large](benchmarks/gpu-large/).

| Run | t_it (ms) | T_eff (GB/s) | Total (s) | Speedup | Efficiency |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 GPU | 7.9273 | 880.4794 | 5.4567 | 1.0000× | 100.00% |
| 4 GPUs, MPI | 2.6036 | 2680.8040 | 4.4769 | 3.0447× | 76.12% |
| 4 GPUs, MPI + hiding | 2.3807 | 2931.8411 | 4.6501 | 3.3298× | 83.25% |

The small grid slowed down on four GPUs. For the large grid, communication hiding
reduced iteration time by 8.6% compared with ordinary MPI.
The local CPU table uses a different grid and a single-thread baseline.

There is no wetting/drying treatment. Equal slabs and root gathering also limit scaling at large process counts.

## Running

From the project root:

```bash
julia --project -e 'using Pkg; Pkg.instantiate()'
USE_GPU=false julia --project -t 4 tests/runtests.jl
USE_GPU=false USE_MPI=true mpiexecjl --project=. -n 4 julia --project=. tests/runtests.jl
USE_GPU=false julia --project -t 4 tests/runtests_v1.jl
USE_GPU=false julia --project -t 4 scripts/dam_break.jl
```

For simulations use `scripts/dam_break.jl`, `scripts/lake_rest.jl` or `scripts/planar_dam_break.jl`.
`NX, NY` override resolution; `DO_VISU=false` disables video frames.
The base regression suite defaults to `31 x (12*ranks)`; `TEST_NX, TEST_NY`
override it. V1 tests divisible, nondivisible and small blocks for the current
process grid. Both runners additionally test Stoker at `128 x (4*ranks)` to `t=2`.
The numerical suites do not generate videos. Use the case scripts to inspect visualization.

On Daint, start the uenv from a Bash terminal in the project directory on scratch:

```bash
uenv image pull julia/26.3:v1  # first setup only
uenv start --view=juliaup,modules julia/26.3:v1
```

In that shell, set `DAINT_ACCOUNT`, `DAINT_TIME` and `CPU_THREADS` from your assigned allocation.
Partition/constraint settings are optional and depend on that allocation.

```bash
: "${DAINT_ACCOUNT:?Set your account}" "${DAINT_TIME:?Set HH:MM:SS}" "${CPU_THREADS:?Set threads per task}"
mkdir -p "$SCRATCH/tmp"
export TMPDIR="$SCRATCH/tmp"
site=(--account="$DAINT_ACCOUNT" --time="$DAINT_TIME")
if [[ -n "${DAINT_PARTITION:-}" ]]; then site+=(--partition="$DAINT_PARTITION"); fi
if [[ -n "${DAINT_CONSTRAINT:-}" ]]; then site+=(--constraint="$DAINT_CONSTRAINT"); fi
srun "${site[@]}" -N1 -n1 --ntasks-per-node=1 --gpus-per-task=1 julia --project -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'

# Tests first: CPU, GPU, MPI and MPI with hiding.
sbatch "${site[@]}" -N1 --cpus-per-task="$CPU_THREADS" slurm/cpu.slurm tests/runtests.jl
sbatch "${site[@]}" -N1 --cpus-per-task=1 slurm/gpu.slurm tests/runtests.jl
NY=256 sbatch "${site[@]}" -N1 -n4 --ntasks-per-node=4 --cpus-per-task=1 slurm/mpi_gpu.slurm tests/runtests.jl
NY=256 HIDE_COMMUNICATION=true sbatch "${site[@]}" -N1 -n4 --ntasks-per-node=4 --cpus-per-task=1 slurm/mpi_gpu.slurm tests/runtests.jl

# Cases and full CPU/GPU benchmark comparison.
sbatch "${site[@]}" -N1 --cpus-per-task="$CPU_THREADS" slurm/cpu.slurm
sbatch "${site[@]}" -N1 --cpus-per-task=1 slurm/gpu.slurm
NX=256 NY=256 sbatch "${site[@]}" -N1 -n4 --ntasks-per-node=4 --cpus-per-task=1 slurm/mpi_gpu.slurm
NX=256 NY=256 HIDE_COMMUNICATION=true sbatch "${site[@]}" -N1 -n4 --ntasks-per-node=4 --cpus-per-task=1 slurm/mpi_gpu.slurm
NX=1024 NY=1024 NT=100 sbatch "${site[@]}" -N1 -n4 --ntasks-per-node=4 --gpus-per-task=1 --cpus-per-task="$CPU_THREADS" slurm/benchmark.slurm gpu
```

The benchmark job runs its tests before timing and saves CSVs in `benchmarks/JOB_ID/`.
Use `CPU_THREADS > 1` for the CPU comparison. To run another simulation case,
pass its script path after a Slurm script. Daint uses `srun` and the uenv's MPI;
GPU jobs set `MPICH_GPU_SUPPORT_ENABLED=1`, `IGG_CUDAAWARE_MPI=1` and one GPU per task.
