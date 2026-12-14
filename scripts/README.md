# Simulation cases and initial conditions

The three cases start with zero velocity on a closed rectangular domain. They
use the Base/xPU solver through `run_case.jl`, which advances the solution,
prints minimum depth and volume drift, and optionally saves an animation.
All commands below run from the repository root in Bash.

The circular case follows the course experiment. Choose the planar case for a
comparison with an exact solution, or the lake to check whether the solver
keeps a level surface at rest. Slides 4 and 7 show the circular setup and what
happens when the wave reaches the shoal. [Course slides](../docs/Oceanography.pdf)

## Run a case

After [installing the Julia project](../README.md#try-it), choose one case:

```bash
USE_GPU=false julia --project=. -t 4 scripts/dam_break.jl
USE_GPU=false julia --project=. -t 4 scripts/planar_dam_break.jl
USE_GPU=false julia --project=. -t 4 scripts/lake_rest.jl
```

The videos are written to `videos/circular_dam_break.mp4`,
`videos/planar_dam_break.mp4` and `videos/lake_at_rest.mp4`. On a single visible
CUDA GPU, use `USE_GPU=true` and one host thread. For Daint, the existing
launcher provides the Julia environment and device binding:

```bash
sbatch --account=pde-on-gpu-2026 --cpus-per-task=1 \
  slurm/gpu.slurm scripts/dam_break.jl
```

MPI simulation cases use y-slabs, so global `NY` must be divisible by the rank
count. Assign one visible GPU per rank, for example on four GPUs:

```bash
NY=256 sbatch --account=pde-on-gpu-2026 --nodes=1 \
  --ntasks=4 --ntasks-per-node=4 --cpus-per-task=1 \
  slurm/mpi_gpu.slurm scripts/dam_break.jl
```

`NX` and `NY` override resolution. `DO_VISU=false` skips recording;
`USE_MPI` enables distributed execution and `HIDE_COMMUNICATION` enables overlap
when multiple ranks and sufficiently large local blocks are available. These
are Boolean strings `true`/`false`. In PowerShell set environment variables
with `$env:USE_GPU="false"` before invoking Julia; Bash's `NAME=value command`
syntax is not PowerShell syntax.

## Shared physical parameters

`parameters.jl` returns a named tuple from `default_parameters()`:

| Parameter | Default | Meaning |
| --- | --- | --- |
| `lx`, `ly` | 20, 20 | Domain lengths; coordinates are centred at zero |
| `nx`, `ny` | 255, 255 | Global physical cell counts |
| `g` | 1 | Gravity in the model's units |
| `ζi`, `ζo` | 1, 0.5 | High and low free-surface levels |
| `R` | 2.5 | Initial circular high-water radius |
| `Bs`, `σs` | 0.5, 2 | Gaussian bed height and width |
| `xs`, `ys` | 5, 0 | Gaussian bed centre |
| `ttot` | 20 | Final physical time |
| `cfl` | 0.5 | CFL factor |
| `nvis` | 10 | Recording/diagnostic interval in timesteps |

These are model units, without an additional dimensional calibration. Change
parameters explicitly with `merge(default_parameters(), (; ...))` when calling
`run_case`; resolution can also be changed through `NX`/`NY`.

## Circular dam break over a bed obstacle

The free surface is initially high inside a disk and low outside:

$$
\zeta(x,y,0)=
\begin{cases}\zeta_i,&x^2+y^2<R^2,\\\zeta_o,&\text{otherwise},\end{cases}
\qquad
B(x,y)=B_s\exp\left[-\frac{(x-x_s)^2+(y-y_s)^2}{\sigma_s^2}\right],
\qquad h=\zeta-B.
$$

`initialize_circular_dam_break!` creates a circular release whose waves interact
with an off-centre Gaussian bed. The bed breaks the otherwise radial symmetry.
At later times the impermeable walls reflect the waves. This is the default
simulation demo and the physical case used for the retained performance runs.

[![Circular release interacting with the Gaussian bed](../videos/circular_dam_break.png)](../videos/circular_dam_break.mp4)

## Planar dam break on a flat bed

`initialize_planar_dam_break!` sets $B=0$ and

$$
\zeta(x,y,0)=h(x,y,0)=
\begin{cases}\zeta_i,&x<0,\\\zeta_o,&x\geq0.\end{cases}
$$

The initial state is uniform in y. A left-going rarefaction and a right-going
bore develop, separated by an intermediate state. Before the waves reach the
walls, the solution can be compared with the analytical Stoker solution.
The [mesh-refinement study](../numerical_validation/README.md) stops at $t=8$;
the animation runs to $t=20$, so its later frames include wall interactions
and should not be compared with the unbounded-domain Stoker reference.

[![Planar dam-break simulation](../videos/planar_dam_break.png)](../videos/planar_dam_break.mp4)

## Lake at rest over the Gaussian bed

`initialize_lake_at_rest!` uses the same Gaussian bed as the circular case,
but a spatially constant surface:

$$
\zeta(x,y,0)=\zeta_o,\qquad h(x,y,0)=\zeta_o-B(x,y),\qquad u=v=0.
$$

Depth varies with the bed while the surface stays level. Since the surface
gradient and advective fluxes vanish, the expected solution is stationary.
This checks that the implementation does not generate spurious currents over
a non-flat bed; tests use a safely submerged bed and verify the equilibrium
up to floating-point tolerances.

[![Stationary lake over a Gaussian bed](../videos/lake_at_rest.png)](../videos/lake_at_rest.mp4)

The default bed height equals the low surface level at the continuous Gaussian
crest, so sampled depths there can be very small. The solver has no wetting/
drying treatment: choose parameters and resolution with strictly positive
sampled depth. Changing `Bs` below `ζo` gives an explicitly submerged crest.

## What the helper files do

- `initial_conditions.jl` fills `h`, `B` and `ζ` using global physical coordinates,
  including each rank's local coordinate range. Newly allocated solver states
  provide the zero velocities and discharges. Reusing an evolved state requires
  clearing those fields as well; the initializer alone does not reset them.
- `run_case.jl` initializes halos, advances to `ttot`, gathers snapshots and
  finalizes MPI/grid resources. Only rank zero writes the animation.
- `visualize.jl` uses CairoMakie to display free-surface elevation, speed and a
  cross-section near `y=ys`. The dotted contour marks half the Gaussian bed
  height when that contour exists. Colours and limits are fixed for the default
  cases; adjust them if changing the physical scales.
- `gpu_device.jl` provides early device selection for the configurable test,
  benchmark and validation runners. The simulation Slurm wrappers expose the
  scheduler-assigned GPU to each rank.
- `plot_style.py` provides the common scientific style used by Python benchmark
  and validation plots; it does not participate in simulation timestepping.

The [numerical-method guide](../src/README.md) explains the discretization and
solver optimizations. These case entry points select Base/xPU; use the test,
validation or benchmark runners to select the other solver implementations.
