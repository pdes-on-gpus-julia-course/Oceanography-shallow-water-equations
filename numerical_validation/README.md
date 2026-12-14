# Numerical validation: Stoker dam break

This study compares the computed planar dam break with the analytical Stoker
solution under mesh refinement. Two completed studies are retained: the serial
CPU reference and xPU v1 on one CUDA GPU, both without MPI. Their saved profiles
and error metrics agree up to floating-point roundoff in these cases.

To inspect the result on slide 8, start with the [error table](#results).
To draw the curves from the saved CSVs, go to [Plot completed data](#plot-completed-data).
To measure a different resolution or backend, [run a new study](#run-the-validation).
[Course slides](../docs/Oceanography.pdf)

## Data and figures

```text
numerical_validation/
  data/
    stoker_serial/       # CSVs, run metadata and completion marker
    stoker_v1_gpu/
  figures/
    stoker_serial/       # five vector plots
    stoker_v1_gpu/
  stoker_convergence.jl  # simulation and analytical-error study
  plot.py               # plotting completed data
```

`summary.csv` holds errors, observed orders, front location and physical
integrity diagnostics. Each resolution has depth/velocity profile CSVs; dense
analytical profiles are in `exact_depth.csv` and `exact_velocity.csv`.
`convergence_table.csv` is a compact derived table in the **data** directory.
No CSVs are written inside `figures/`. Run metadata and the real `COMPLETE`
marker stay with the data. The plotter rejects an incomplete run or a remaining
`RUNNING` marker.

## Run the validation

All commands run from the repository root. Instantiate the Julia project as
shown in the [main guide](../README.md#try-it). A serial study can run locally:

```bash
julia --project=. -t 1 numerical_validation/stoker_convergence.jl \
  --solver serial --backend cpu --no-mpi \
  --nx 128 256 512 1024 --time 8 --cfl 0.5 \
  --output-dir numerical_validation/data/my_serial_run
```

Use a **new** output directory for every run: the script refuses existing
paths. Without `--output-dir`, the default is
`numerical_validation/data/stoker-SOLVER-BACKEND-JOB_OR_TIME/`.
The commands use Bash line continuation; in PowerShell write each command on
one line. Every Julia process loads one solver/backend.

On Daint, submit the serial reference through the CPU launcher:

```bash
sbatch --account=pde-on-gpu-2026 --partition=normal --constraint='gh&gpu' \
  --nodes=1 --ntasks=1 --cpus-per-task=1 --time=01:00:00 \
  slurm/cpu.slurm numerical_validation/stoker_convergence.jl \
  --solver serial --backend cpu --no-mpi \
  --nx 128 256 512 1024 --time 8 --cfl 0.5 \
  --output-dir numerical_validation/data/my_serial_run
```

For xPU v1 on one GPU:

```bash
sbatch --account=pde-on-gpu-2026 --partition=normal --constraint='gh&gpu' \
  --nodes=1 --ntasks=1 --cpus-per-task=1 --time=01:00:00 \
  slurm/gpu.slurm numerical_validation/stoker_convergence.jl \
  --solver xpu_v1 --backend gpu --no-mpi \
  --nx 128 256 512 1024 --time 8 --cfl 0.5 \
  --output-dir numerical_validation/data/my_v1_gpu_run
```

Use `--solver xpu_v1 --backend cpu` with the CPU launcher and the desired
`--cpus-per-task` for a threaded run, or select `cpu_v2` for the CPU-specialized
implementation. Supported solvers are `serial`, `xpu`/`base`, `xpu_v1`/`v1`,
`cpu_v2` and `gpu_v2`; serial requires one CPU thread.

An optional four-GPU MPI study uses the externally supplied ranks:

```bash
sbatch --account=pde-on-gpu-2026 --partition=normal --constraint='gh&gpu' \
  --nodes=1 --ntasks=4 --ntasks-per-node=4 --cpus-per-task=1 --time=01:00:00 \
  slurm/mpi_gpu.slurm numerical_validation/stoker_convergence.jl \
  --solver xpu_v1 --backend gpu --mpi --hide-communication \
  --nx 128 256 512 1024 --time 8 --cfl 0.5 \
  --output-dir numerical_validation/data/my_v1_gpu_mpi4_run
```

The script does not spawn MPI ranks or round grids to fit a decomposition.
Base's global `ny` must be divisible by the rank count. Hiding needs multiple
ranks and sufficient local cells; GPU MPI needs CUDA-aware MPI. The checked-in
results are single-rank studies and do not establish MPI equivalence.

```bash
julia --project=. numerical_validation/stoker_convergence.jl --help
```

## Plot completed data

Plotting needs Python and Matplotlib, without Julia, MPI or CUDA:

```bash
python -m pip install -r requirements.txt
python numerical_validation/plot.py numerical_validation/data/stoker_serial --formats pdf --replace
python numerical_validation/plot.py numerical_validation/data/stoker_v1_gpu --replace

# Plot a new study
python numerical_validation/plot.py numerical_validation/data/my_serial_run
```

The default output is `numerical_validation/figures/INPUT_DIRECTORY_NAME/`.
Every figure is exported as a vector PDF and a PNG preview. Use `--out PATH`
for a different figure directory, `--formats pdf` for PDFs only, or
`--formats pdf png svg` for all formats. `--replace` permits regenerating an
existing figure directory. Existing data are not re-simulated when plotting.

Copy the complete **data** directory from the cluster, including its completion
marker, to reproduce figures elsewhere. Commit only selected completed studies
if retaining them in the repository. Do not create a `COMPLETE` file manually
to bypass a failed or unfinished simulation.

## Definition of the study

The planar initial condition has a flat bed, depth 1 on the left and 0.5 on
the right, zero initial velocity, gravity 1 and a 20 x 20 domain. Square grids
128², 256², 512² and 1024² are integrated to the same physical time **t=8** at
**CFL=0.5**. The final CFL step is clipped to land on that time.

Even `nx` puts the initial jump on a cell face on every grid. By default both
directions are refined; `--ny N` instead keeps the transverse resolution fixed
and should be labelled as a separate study. With a fixed CFL, spatial and
temporal resolution change together: the measured order is not a pure spatial
order. A separate `--cfl 0.25` study can assess time-integration sensitivity.

The analytical solution has a left-going rarefaction, an intermediate state
and a right-going bore. Here the intermediate depth is approximately **0.726920**,
velocity **0.294807**, and bore speed **0.944391**. At t=8 the exact bore is
at **x=7.555125**. The first wave reaches a wall at t=10; the script rejects
requested times at or after the analytical solution's wall-arrival limit.

Depth is sampled at cell centres and x-velocity at faces. Saved numerical
profiles are averaged over y; error norms use all physical rows. Every step
checks finite fields, strictly positive depth, relative volume drift at most
`1e-10` and transverse velocity at most `1e-12`. The final transverse variation
in depth and x-velocity must also stay below `1e-12`. Halos are excluded.
These per-step checks make this an accuracy study, not a performance benchmark.

## Results

The table shows the serial study; GPU v1 gives the same numbers at the displayed
precision. Errors decrease for both fields throughout the retained sequence.

| Grid | Relative L1 depth [%] | Relative L1 velocity [%] | Observed p(h) | Observed p(u) | Bore position error |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128 x 128 | 0.50960 | 2.23706 | - | - | 0.016039 |
| 256 x 256 | 0.31433 | 1.25657 | 0.695 | 0.836 | 0.007294 |
| 512 x 512 | 0.17193 | 0.74182 | 0.871 | 0.758 | 0.005791 |
| 1024 x 1024 | **0.10163** | **0.40962** | 0.758 | 0.858 | **0.002480** |

Maximum relative volume drift over all stored grids/timesteps is about
**1.11e-15 for serial** and **2.22e-16 for GPU v1**. Transverse velocity stays
zero, with final depth/velocity transverse spreads below 2.8e-14. This supports
conservation and planar symmetry for these runs; it does not prove general
positivity or backend equivalence for all problems.

The five GPU-v1 figures are shown below. Corresponding serial PDFs are linked
for comparison. Regenerate PNGs from the serial CSVs when needed.

### Depth profiles: rarefaction, plateau and bore

Refinement resolves the left rarefaction and the intermediate plateau while
reducing the numerical smoothing of the bore near x=7.56. The discontinuity
is spread over several numerical cells, so a narrow pointwise mismatch at the
front is expected even when the integrated error decreases. Small overshoots
are also visible near the bore: the method has no monotonicity limiter, and
decreasing L1 error does not imply monotone pointwise convergence at the front.

[![GPU v1 depth profiles versus analytical Stoker](figures/stoker_v1_gpu/profiles_depth.png)](figures/stoker_v1_gpu/profiles_depth.pdf)

[Serial depth profiles](figures/stoker_serial/profiles_depth.pdf).

### Velocity profiles: convergence on the staggered face grid

The computed face velocities approach the analytical expansion and intermediate
velocity plateau. The relative L1 velocity error falls from **2.24% to 0.410%**.
Velocity and depth live at different sample locations; the comparison uses the
analytical solution at each field's actual grid locations.

[![GPU v1 velocity profiles versus analytical Stoker](figures/stoker_v1_gpu/profiles_velocity.png)](figures/stoker_v1_gpu/profiles_velocity.pdf)

[Serial velocity profiles](figures/stoker_serial/profiles_velocity.pdf).

### L1 convergence: decreasing integrated error

Absolute L1 depth error decreases from **0.07638 to 0.01525**, and velocity
error from **0.09107 to 0.01664**. The O(dx) line is a reference slope anchored
to the finest-grid error, not a fitted order or an acceptance threshold.
The plotted definition is

$$
E_{L^1}=\frac{\Delta x}{N_y}\sum_{i,j}|f_{i,j}-f^{\rm exact}_{i,j}|.
$$

Relative L1 divides the absolute discrete difference sum by the corresponding
exact-profile absolute sum. The existing face-grid velocity summation is
retained; no alternative quadrature or exact cell averaging is substituted.

[![GPU v1 integrated L1 error versus grid spacing](figures/stoker_v1_gpu/l1_convergence.png)](figures/stoker_v1_gpu/l1_convergence.pdf)

[Serial L1 convergence](figures/stoker_serial/l1_convergence.pdf).

### Observed order: roughly 0.7-0.9 over this sequence

For consecutive grids, the script computes

$$
p=\frac{\log(E_{\rm coarse}/E_{\rm fine})}
        {\log(\Delta x_{\rm coarse}/\Delta x_{\rm fine})}.
$$

Depth orders range from **0.695 to 0.871** and velocity orders from **0.758
to 0.858**. The first grid has no preceding pair and stores `NaN`. A
first-order upwind method applied to a discontinuous solution need not produce
exactly p=1 on every finite refinement pair. Shock alignment, numerical
smoothing and the coupled time refinement affect these measurements; the
curve does not establish an asymptotic order from four grids alone. Linf
errors at a discontinuity need not decrease monotonically either.

[![GPU v1 observed order for consecutive refinement pairs](figures/stoker_v1_gpu/observed_order.png)](figures/stoker_v1_gpu/observed_order.pdf)

[Serial observed order](figures/stoker_serial/observed_order.pdf).

### Bore position: improving front-location diagnostic

The absolute location error falls from **0.0160 to 0.00248** model-length
units. The detector interpolates the unique downstream descending crossing of
`h=(h_middle+h_right)/2`; its uncertainty depends on front width and grid
spacing. It is not a Rankine-Hugoniot verification or a guaranteed high-order
shock tracker. Missing or multiple crossings give `NaN` and a recorded crossing
count instead of an artificial zero error.

[![GPU v1 bore-location error versus grid spacing](figures/stoker_v1_gpu/bore_position_error.png)](figures/stoker_v1_gpu/bore_position_error.pdf)

[Serial bore-position diagnostic](figures/stoker_serial/bore_position_error.pdf).

## Relation to the tests

The analytical routines are shared with `tests/stoker_validation.jl`.
The [regression test suite](../tests/README.md) includes quick/fixed-resolution
Stoker acceptance tests. This refinement study instead records error trends
across resolutions and imposes physical-integrity checks; it does not require
monotone order, apply the 255-column acceptance limits to every grid, or
assert equivalence between independently submitted jobs.
