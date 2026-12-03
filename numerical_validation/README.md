# Stoker mesh convergence

Run this study on ALPS/Daint from the repository root. No solver or existing test
is modified. Simulation and plotting are separate commands; no timings here are
performance benchmarks (physical diagnostics run at **every time step**).

## Reused code

- `tests/stoker_validation.jl`: middle-state solve, exact Stoker profiles and
  `stoker_errors`. Including it does not execute its standalone simulation.
- `src/ShallowWater2D.jl`: default serial reference solver, loaded by that module.
- Existing xPU/base, xPU_v1, CPU_v2 and experimental GPU_v2 modules, when selected.
- `scripts/parameters.jl` and the planar initial condition imported through
  `StokerValidation`: same physical parameters and initialization as the tests.
- `scripts/gpu_device.jl` and the existing `slurm/` launchers for real CUDA runs.

Only one solver/backend is loaded per Julia process. To compare implementations,
submit separate jobs with identical grids, time, CFL and transverse resolution.

## Study definition

Defaults: **128x128, 256x256, 512x512, 1024x1024**, physical time **t=8**, CFL=0.5,
flat bed, h_left=1, h_right=0.5, g=1, domain 20x20, initially zero velocity.
These are the repository's model units, not an additional dimensional calibration.

- All simulations stop at the same physical time, with the final CFL step clipped.
- The script rejects a time at or after the first arrival at a wall:
  `min(lx/(2*sqrt(g*h_left)), lx/(2*shock_speed))`.
- Even `nx` is required so that the initial discontinuity is on a cell face on
  every grid. Resolutions are sorted and deduplicated.
- Both directions are refined by default. `--ny N` instead embeds the planar
  problem in a fixed-width grid; label this separately from square-grid refinement.
- CFL is held fixed, so this measures **combined spatial/time refinement**,
  not the spatial order in isolation. An optional second campaign at CFL=0.25
  helps assess sensitivity to time integration.
- Depth is compared at cell centres; velocity at x-faces. Saved numerical curves
  are averaged over y; the error norms use **all physical rows**, not just that average.
- Every step checks finite physical fields, strictly positive depth, relative
  volume drift <=1e-10 and max(abs(Vy)) <=1e-12. Final transverse variation in h
  and Vx must also be <=1e-12. Ghost cells are excluded from physical diagnostics.

## ALPS commands

Use the same Julia uenv/MPI setup as the existing repository launchers. The
commands below submit computation to Slurm; they do not run on the login node.
Set up/instantiate the repository environment first if not already done, using
the repository's existing ALPS setup. No Julia dependencies have been added.

### Recommended baseline: existing serial solver

```bash
sbatch --account=pde-on-gpu-2026 --partition=normal --constraint='gh&gpu' \
  --nodes=1 --ntasks=1 --cpus-per-task=1 --time=01:00:00 \
  slurm/cpu.slurm numerical_validation/stoker_convergence.jl \
  --solver serial --backend cpu --no-mpi \
  --nx 128 256 512 1024 --time 8 \
  --output-dir numerical_validation/results/stoker_serial
```

### CPU xPU_v1 with four threads

```bash
sbatch --account=pde-on-gpu-2026 --partition=normal --constraint='gh&gpu' \
  --nodes=1 --ntasks=1 --cpus-per-task=4 --time=01:00:00 \
  slurm/cpu.slurm numerical_validation/stoker_convergence.jl \
  --solver xpu_v1 --backend cpu --no-mpi \
  --nx 128 256 512 1024 --time 8 \
  --output-dir numerical_validation/results/stoker_v1_cpu
```

Use `--solver cpu_v2` for the existing optimized CPU implementation and choose a
different output directory. No new numerical implementation is introduced here.

### One GPU, existing xPU_v1

```bash
sbatch --account=pde-on-gpu-2026 --partition=normal --constraint='gh&gpu' \
  --nodes=1 --ntasks=1 --cpus-per-task=1 --time=01:00:00 \
  slurm/gpu.slurm numerical_validation/stoker_convergence.jl \
  --solver xpu_v1 --backend gpu --no-mpi \
  --nx 128 256 512 1024 --time 8 \
  --output-dir numerical_validation/results/stoker_v1_gpu
```

### Optional: four GPUs with MPI and communication hiding

```bash
sbatch --account=pde-on-gpu-2026 --partition=normal --constraint='gh&gpu' \
  --nodes=1 --ntasks=4 --ntasks-per-node=4 --cpus-per-task=1 --time=01:00:00 \
  slurm/mpi_gpu.slurm numerical_validation/stoker_convergence.jl \
  --solver xpu_v1 --backend gpu --mpi --hide-communication \
  --nx 128 256 512 1024 --time 8 \
  --output-dir numerical_validation/results/stoker_v1_gpu_mpi4
```

MPI uses the ranks supplied by `srun`; the script never spawns another launcher.
CUDA-aware MPI is required, as in the tests. Use `--solver xpu` for the slab
implementation; its global ny must be divisible by the rank count. The script
does not round the grid to accommodate a decomposition. Hiding needs enough
local cells for the existing solver's boundary widths.

Each output directory must be new. Omit `--output-dir` for an automatic name
containing solver, backend and Slurm job ID. To check options on ALPS:

```bash
julia --project numerical_validation/stoker_convergence.jl --help
```

### Plot after a successful job

Use a Python environment with the repository's `requirements.txt` (Matplotlib
3.3+). Plotting has no Julia, MPI or GPU dependency. On ALPS, request an
appropriate interactive CPU allocation if your site policy requires one.

```bash
python3 numerical_validation/plot.py numerical_validation/results/stoker_serial --replace
python3 numerical_validation/plot.py numerical_validation/results/stoker_v1_gpu --replace
```

Figures are individual vector PDFs by default, with embedded fonts and the shared
7.2 x 4.5 inch scientific style. Use `--formats png pdf svg` for all three,
or `--out NEW_DIRECTORY` to regenerate without overwriting existing figures.
The plotter requires a `COMPLETE` marker, so a failed/unfinished simulation is
not silently treated as a completed study.

## Outputs and interpretation

| Output | Content |
| --- | --- |
| `summary.csv` | Grid, physical time, steps, absolute/relative L1, Linf, consecutive observed orders, bore and physical diagnostics |
| `depth_nxN_nyM.csv` | Cell-centred x, numerical y-average, analytical h |
| `velocity_nxN_nyM.csv` | Face-centred x, numerical y-average, analytical Vx |
| `exact_depth.csv`, `exact_velocity.csv` | Dense analytical curves produced by the existing reference routine |
| `metadata.txt` | Options, Julia, MPI/CUDA details, Slurm context, Git revision/status and input source hashes |
| `RUNNING` / `COMPLETE` | Incomplete/completed run marker |
| `figures/` | Five individual figures plus a compact `convergence_table.csv` |

L1 is the existing test definition: `dx*sum(abs(numerical-exact))/ny` for h
and Vx. Relative L1 divides the absolute discrete difference sum by the
corresponding exact-profile absolute sum. Thus velocity retains the existing
face-grid sum convention; no alternative quadrature or exact cell averaging
has been substituted. Raw floating-point values are saved without rounding.

For consecutive grids, the observed order is
`p=log(E_coarse/E_fine)/log(dx_coarse/dx_fine)`, using **absolute L1** errors.
The first row has `NaN` because no previous grid exists. With fewer than two
resolutions the order plot has no measured points. The O(dx) line is a visual
guide, not a fit or an acceptance criterion. Do not require high order or
monotonic Linf convergence across a discontinuity; exact shock alignment with
sample locations can also affect successive L1 estimates. Inspect profiles and
the error trend over several grids rather than treating one pair as conclusive.

The bore diagnostic is the unique descending crossing of
`h=(h_middle+h_right)/2` on the downstream side, interpolated between cell
centres, versus `x_exact=shock_speed*t`. Its position uncertainty is of order
the front width/grid spacing, and it is **not** a Rankine-Hugoniot verification
or a guaranteed high-order shock tracker. Missing/multiple crossings produce
`NaN` and a recorded crossing count, not a fictitious zero error.

The study imposes physical-integrity checks, but deliberately adds no assertion
that the convergence order or error must improve at every refinement. It also
does not apply the fixed 255-column Stoker acceptance thresholds to all grids.
An independent CPU/GPU comparison can use the same CSV/profile definitions;
this script does not automatically assert cross-job backend equivalence.

Generated results are ignored by Git. Retain the selected final CSVs, figures
and metadata for submission (for example with `git add -f` on selected paths).
No measurements are bundled or claimed before the ALPS jobs have run.

## Transfer completed results to the local checkout

`git add .` does **not** include ignored run directories. A clean `git status`
after successful simulation/plotting therefore does not mean that the results
have been committed. To retain the two runs above, run on ALPS:

```bash
git add -f numerical_validation/results/stoker_serial numerical_validation/results/stoker_v1_gpu
git commit -m "Add Stoker convergence results and figures"
git push
```

Then run `git pull` in the local repository. The complete directories, including
`COMPLETE`, CSVs, metadata and already generated figures, will be available.
No simulation or plotting rerun is necessary. Alternatively, copy both complete
directories directly from ALPS without using Git. Never manufacture a
`COMPLETE` marker to work around missing output.

If generating figures locally in PowerShell, put each command on one line;
do not append the Bash line-continuation character `\`:

```powershell
python numerical_validation/plot.py numerical_validation/results/stoker_serial
```

If the downloaded run already contains `figures/`, open those figures directly,
or use `--out NEW_DIRECTORY` to produce another set without overwriting them.
