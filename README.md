# Shallow Water on CPUs and GPUs

A Julia simulation of two-dimensional shallow-water flows, from a serial
reference to threaded CPUs and distributed CUDA GPUs. Developed for the
[ETH Zurich PDE-on-GPU course](https://pde-on-gpu.vaw.ethz.ch/).

## Test status

[![CI status](https://github.com/pdes-on-gpus-julia-course/Oceanography-shallow-water-equations/actions/workflows/ci.yml/badge.svg)](https://github.com/pdes-on-gpus-julia-course/Oceanography-shallow-water-equations/actions/workflows/ci.yml)

[![Circular dam-break animation over a Gaussian bed](videos/circular_dam_break.gif)](videos/circular_dam_break.mp4)

*A circular release spreads across the domain and interacts with an underwater
obstacle. Click the animation to open the full video.*

## Three flows to explore

| Planar dam break | Lake at rest |
| --- | --- |
| [![Planar dam-break simulation](videos/planar_dam_break.png)](videos/planar_dam_break.mp4) | [![Lake at rest over a Gaussian bed](videos/lake_at_rest.png)](videos/lake_at_rest.mp4) |
| A rarefaction and a moving bore, with an analytical solution available before wall reflections. | A level water surface over uneven terrain: an equilibrium the solver should preserve. |

The animations show water-surface elevation, speed and a cross-section through
the domain. See the [simulation guide](scripts/README.md) for the initial
conditions and how to run each case.

## Try it

From the repository root, install the Julia dependencies and run the circular
case on four CPU threads:

```bash
julia --project=. -e 'using Pkg; Pkg.resolve(); Pkg.instantiate()'
julia --project=. -t 4 scripts/dam_break.jl
```

CPU is the default backend. The simulation saves its animation in `videos/`.
The [simulation guide](scripts/README.md#run-a-case) covers the other cases,
CUDA execution and cluster runs. The code supports Julia 1.10 or newer.

## Accuracy and scaling

The method is checked against the analytical Stoker dam break and compared
with the serial reference. Parallel implementations run on CPU threads or
CUDA, with MPI for larger problems.

| Analytical validation | GPU strong scaling |
| --- | --- |
| [![Depth profiles approaching the analytical Stoker solution](numerical_validation/figures/stoker_v1_gpu/profiles_depth.png)](numerical_validation/README.md#results) | [![Base solver strong scaling on up to four GPUs](benchmarks/figures/gpu_strong_speedup.png)](benchmarks/README.md#results) |

- **Accuracy:** at 1024 x 1024, the retained Stoker studies reach about **0.102%
  depth error** and **0.410% velocity error** in the relative L1 norm.
- **Strong scaling:** Base reaches about **3.25x speedup on four GPUs** for an
  8192 x 8192 grid, approximately **81% efficiency**.
- **Weak scaling:** about **90% efficiency on 16 GPUs** with 4096 x 4096 cells
  per GPU and communication hiding enabled.

These are results for the saved configurations, not universal performance
guarantees. The detailed studies explain the measurement protocol, variability
and limitations.

## Go further

| Guide | What you will find |
| --- | --- |
| [Simulation cases](scripts/README.md) | Initial conditions, parameters and animations |
| [Numerical method](src/README.md) | Staggered grid, timestep, boundaries and solver optimizations |
| [Numerical validation](numerical_validation/README.md) | Run the Stoker refinement study and understand its figures |
| [Performance](benchmarks/README.md) | Run CPU/GPU benchmarks and explore the retained results |
| [Tests](tests/README.md) | Numerical regression checks, MPI/CUDA checks and Python tests |
