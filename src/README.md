# Numerical method and solver implementations

The solvers advance the two-dimensional shallow-water equations over a fixed
bed. They share the same staggered discretization and wall conditions; their
main differences are execution backend, domain decomposition and kernel layout.
The [initial conditions](../scripts/README.md), [validation](../numerical_validation/README.md)
and [performance results](../benchmarks/README.md) are documented separately.

For a first pass, follow a face velocity through the four stages of [one timestep](#one-timestep).
The serial implementation in [ShallowWater2D.jl](ShallowWater2D.jl) uses the same update
order as the parallel solvers. Slides 3–6 put the fields, grid and execution stages side by side.
[Course slides](../docs/Oceanography.pdf)

## Equations and unknowns

Let $h>0$ be water depth, $B$ the fixed bed elevation, $\zeta=h+B$ the free
surface, $\mathbf V=(u,v)$ velocity and $\mathbf q=h\mathbf V$ discharge.
The continuous equations are

$$
\partial_t h+\nabla\cdot\mathbf q=0,
\qquad
\partial_t\mathbf q+\nabla\cdot(\mathbf q\otimes\mathbf V)
=-gh\nabla\zeta.
$$

For smooth positive-depth fields, continuity converts the momentum equation to

$$
\partial_t\mathbf V+(\mathbf V\cdot\nabla)\mathbf V=-g\nabla\zeta.
$$

The implementation advances **velocity in this primitive form** and updates
depth with conservative face fluxes. It is not a Godunov/Riemann-solver
implementation of the conservative momentum equations. Bed forcing enters
through the gradient of the free surface rather than a separate discretized
$h\nabla B$ term.

## Staggered Arakawa C-grid

The rectangular domain is $[-L_x/2,L_x/2]\times[-L_y/2,L_y/2]$, with uniform
$\Delta x=L_x/N_x$ and $\Delta y=L_y/N_y$. Physical serial arrays are:

| Location | Fields | Dimensions |
| --- | --- | --- |
| Cell centres | `h`, `B`, `ζ` | $N_x\times N_y$ |
| Faces normal to x | `Vx`, `qx` | $(N_x+1)\times N_y$ |
| Faces normal to y | `Vy`, `qy` | $N_x\times(N_y+1)$ |

Cell centres are half a cell inside the walls; normal velocity faces lie on
the walls. Work arrays hold face depths, cell/vertex discharge averages and
velocity differences. Distributed arrays additionally contain halo cells;
`nx` and `ny` in the parameter tuple always describe the **global physical**
problem, not the local allocation including halos.

## One timestep

### 1. Prepare averages and old-state differences

Average adjacent cell depths onto interior velocity faces:

$$
h^x_{i+1/2,j}=\tfrac12(h_{i,j}+h_{i+1,j}),\qquad
h^y_{i,j+1/2}=\tfrac12(h_{i,j}+h_{i,j+1}).
$$

Average x- and y-face discharges to cell centres (`qxc`, `qyc`) and the cross
face/vertex locations (`qxv`, `qyv`). Store velocity differences in both
directions before changing either velocity component. These differences are
plain differences; division by grid spacing occurs in the momentum update.
Preparing them first prevents the in-place x update from contaminating the
old-state information needed by the y update.

### 2. Advance face velocities with upwind advection

Write $a^+=\max(a,0)$ and $a^-=\min(a,0)$. At an interior x-face, the
streamwise contribution is

$$
A_{xx}=\frac{q_{xc,L}^{+}(u_i-u_{i-1})
                   +q_{xc,R}^{-}(u_{i+1}-u_i)}{h^x\Delta x}.
$$

The transverse contribution uses the corresponding vertex-averaged y discharge:

$$
A_{xy}=\frac{q_{yv,D}^{+}(u_j-u_{j-1})
                   +q_{yv,U}^{-}(u_{j+1}-u_j)}{h^x\Delta y}.
$$

The face index is suppressed where it is unchanged. The y-momentum update is
analogous, using `qxv`, `qyc` and $h^y$. The explicit velocity update is

$$
u^{n+1}_{i+1/2,j}=u^n_{i+1/2,j}
-\Delta t\left(A_{xx}+A_{xy}
+g\frac{\zeta^n_{i+1,j}-\zeta^n_{i,j}}{\Delta x}\right),
$$

$$
v^{n+1}_{i,j+1/2}=v^n_{i,j+1/2}
-\Delta t\left(A_{yx}+A_{yy}
+g\frac{\zeta^n_{i,j+1}-\zeta^n_{i,j}}{\Delta y}\right).
$$

The advection is first-order upwind and the velocity update uses forward Euler.
There is no slope reconstruction or higher-order Runge-Kutta stage.

### 3. Form new discharge using old depth

Use the newly computed normal velocity to select the upwind old cell depth:

$$
q^*_{x,i+1/2,j}=(u^{n+1}_{i+1/2,j})^+h^n_{i,j}
               +(u^{n+1}_{i+1/2,j})^-h^n_{i+1,j},
$$

with the analogous y-face expression. Thus the flux stage uses new velocities
and pre-depth-update depths. The stored `qx` and `qy` are the most recently
computed face fluxes; they are not recomputed after the depth update below.

### 4. Update depth and rebuild the surface

$$
h^{n+1}_{i,j}=h^n_{i,j}-\Delta t\left[
\frac{q^*_{x,i+1/2,j}-q^*_{x,i-1/2,j}}{\Delta x}
+\frac{q^*_{y,i,j+1/2}-q^*_{y,i,j-1/2}}{\Delta y}\right],
\qquad \zeta^{n+1}=h^{n+1}+B.
$$

Flux differences telescope over physical cells. With zero wall discharge and
consistent shared MPI faces, total water volume is conserved up to roundoff.
Velocity and depth are updated sequentially; the full step is not a single
simultaneous forward-Euler update of all conservative variables.

## CFL step and walls

The timestep uses global physical-field maxima:

$$
c=\sqrt{g\max h},\qquad
\Delta t_{\rm CFL}=\frac{\mathrm{CFL}}
{(\max|u|+c)/\Delta x+(\max|v|+c)/\Delta y},
\qquad
\Delta t=\min(\Delta t_{\rm CFL},t_{\rm end}-t).
$$

MPI maxima are reduced across ranks so every rank advances with the same step.
The default CFL factor is 0.5. Finite-time simulations clip the last step to
the prescribed final physical time; benchmarks instead measure a fixed number
of steps.

Walls are impermeable: normal velocity and normal discharge stay zero.
Tangential velocity-difference work values at physical walls are kept zero;
tangential velocity itself is not forced to zero. A flat free surface with
zero velocity therefore remains at rest over the initialized bed up to
roundoff in the tested configurations.

There is **no wetting/drying model or positivity limiter**. Positive depth is
required by the face-depth divisions. Regression and validation runs check
positivity and conservation; these checks do not turn the method into a
positivity-preserving scheme. Discontinuous Stoker waves exhibit numerical
smoothing and observed L1 orders below one over the retained mesh sequence.

## Implementations and optimizations

| Selection | Source | Execution and decomposition |
| --- | --- | --- |
| `serial` | `ShallowWater2D.jl` | Straightforward Julia array reference on one CPU thread |
| `xpu` / `base` | `ShallowWater2D_xPU_MPI.jl` | ParallelStencil Threads/CUDA; MPI slabs along y |
| `xpu_v1` / `v1` | `ShallowWater2D_xPU_MPI_v1.jl` | ParallelStencil Threads/CUDA; Cartesian x/y MPI blocks |
| `cpu_v2` / `cpu` | `ShallowWater2D_CPU_v2.jl` | CPU-specialized fused/SIMD loops; direct Cartesian MPI |
| `gpu_v2` / `gpu` | `ShallowWater2D_GPU_v2.jl` | Experimental CUDA specialization; explicit selection |

All use Float64 state arrays. Backend selection occurs when the module is
loaded; use a separate Julia process to switch backend or solver. Base and
v1 deliberately expose the same module name.

### Base: threaded/GPU stencil kernels and slab MPI

The array expressions become explicit ParallelStencil kernels, using Julia
threads or CUDA with scalar GPU indexing disabled. State and work arrays are
allocated once and reused. Reciprocal grid spacings are cached.

MPI distributes full-width slabs along y through ImplicitGlobalGrid. Global
`ny` must be divisible by the number of ranks; each rank owns at least two
physical rows. Cell fields overlap differently from normal face fields because
an interface face is shared. Ghost exchanges provide the neighbors needed by
the next stage. Bed values are initialized from global coordinates, and surface
values are rebuilt from exchanged depth plus the fixed bed.

### v1: two-dimensional Cartesian decomposition

The domain is split along both x and y. Remainder cells are assigned to the
first coordinates in each process direction, supporting uneven global grids
without changing the physical resolution. Global offsets preserve the same
initial condition on every decomposition. Cartesian topology and halo exchange
use ImplicitGlobalGrid; gathers reconstruct physical fields without counting
shared faces or halos twice.

This adds decomposition flexibility. It does not guarantee a lower runtime:
the [retained GPU comparisons](../benchmarks/README.md#gpu-absolute-runtime)
show Base ahead of v1 for the plotted configurations.

### CPU v2: reduce memory passes and expose contiguous SIMD loops

- Threads distribute columns; inner x loops follow Julia's contiguous array
  dimension and use `@inbounds @simd`.
- Face depths are evaluated on demand, removing the `hx`/`hy` arrays and their
  write/read passes.
- A face's velocity update and upwind-discharge construction are fused.
- Depth and surface updates are fused; after halo exchange, only surface halo
  strips and corners need refreshing.
- Cross terms are computed only where consumed. Wall work is separated from
  the interior to reduce branches in arithmetic loops.
- CFL maxima use threaded column scans and reusable padded scratch buffers.
  Scratch belongs to chunk IDs rather than thread IDs, remaining safe if tasks
  migrate. The three maxima share one MPI reduction.
- Cartesian communicators and packed halo exchanges use MPI.jl directly.
  Reusable contiguous buffers also handle strided x strips. Directional y-then-x
  exchange propagates corner values.

These changes reduce work and memory traffic while retaining the reference
update dependencies. They do not establish a measured hardware-bandwidth or
FLOP/s limit; the benchmark plots report whole-timestep time and cell throughput.

### Communication hiding on CPU and GPU

Hiding computes outgoing boundary values first, starts communication, and then
computes the independent interior. There are two exchange stages: face fluxes
and velocities, then depth. Boundary widths must include all send values and
leave a valid local interior; hiding requires multiple MPI ranks.

On CPU, `cpu_halo_overlap.jl` owns separate buffers for each active face until
`Waitall`, posts nonblocking receives/sends, computes interior row tiles and
polls MPI progress between tiles. The y exchange finishes before x is packed
so corners use fresh values. On GPU, ParallelStencil's range splitter and
communication-hiding machinery schedule the boundary/interior work and halo
exchange. Correctness depends on producing all outgoing values before MPI
accesses them; tests exercise the actual splitter with signed flow and poisoned
buffers.

### GPU v2: asynchronous kernel submission

GPU v2 removes face-depth work arrays, combines the velocity-component kernel
and queues ordinary timestep kernels on the current task's CUDA stream.
Stream ordering preserves dependencies without a host wait after every launch.
It reuses GPU pack/unpack buffers for direct CUDA-aware MPI exchange; packing
completes before MPI reads a device buffer. `step!` synchronizes before return,
including in the no-MPI case. It also supports the communication-hiding path.

GPU v2 remains experimental and is not part of the retained Base/v1 performance
curves. A test-only CPU substitution checks its numerical/packing kernels, but
cannot validate CUDA stream ordering or CUDA-aware MPI.

## Interface and verification

All solvers expose `initialize_state`, `compute_timestep` and `step!`.
Distributed versions additionally provide `initialize_halos!`, `gather_state`,
`synchronize_backend`, `volume`, `minimum_depth` and `finalize_grid`. Initialize
halos after filling initial fields, and finalize the grid in a `finally` block.

[Regression tests](../tests/README.md) compare physical fields and CFL steps
with the actual serial solver, plus walls, halos, shared faces and conservation.
[Stoker refinement](../numerical_validation/README.md) measures analytical error
under mesh/time refinement. [Benchmarks](../benchmarks/README.md) measure runtime
with warm-up and diagnostics outside the timed interval. These answer different
questions and should be reported separately.
