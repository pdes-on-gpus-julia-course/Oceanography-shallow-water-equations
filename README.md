# Shallow-water simulation

Project for ETH Zürich's [PDE-on-GPU course](https://pde-on-gpu.vaw.ethz.ch/).
The model is 2D, with a staggered C-grid, upwind advection and explicit time stepping.
`src/ShallowWater2D.jl` contains the original serial solver.
`src/ShallowWater2D_xPU_MPI.jl` contains the parallel solver used by the case and benchmark scripts.
ParallelStencil runs the same kernels on CPU threads or CUDA GPUs. MPI splits the domain into y-slabs.

From the project directory:

```bash
julia --project -e 'using Pkg; Pkg.instantiate()'
USE_GPU=false julia --project -t 4 scripts/dam_break.jl
USE_GPU=false julia --project -t 4 tests/runtests.jl
```

The other cases are `scripts/lake_rest.jl` and `scripts/planar_dam_break.jl`.
CairoMakie saves the animations in `videos/`.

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
