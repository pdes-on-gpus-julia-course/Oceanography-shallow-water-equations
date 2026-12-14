# Shallow water on CPUs and GPUs

[![CI status](https://github.com/pdes-on-gpus-julia-course/Oceanography-shallow-water-equations/actions/workflows/ci.yml/badge.svg)](https://github.com/pdes-on-gpus-julia-course/Oceanography-shallow-water-equations/actions/workflows/ci.yml) &nbsp; [Course slides (PDF)](docs/Oceanography.pdf) · [Run a case](#try-it) · [Results](#accuracy-and-scaling) · [Solver guide](src/README.md)

Release a circular column of water in a closed basin and the front spreads in a ring. When it reaches the shoal on the right, the ring bends. This Julia project follows that wave from a serial reference solver to a distributed CUDA implementation.

[![Circular dam break over an off-centre Gaussian shoal. Open the full animation.](videos/circular_dam_break.gif)](videos/circular_dam_break.mp4)

*The animation shows surface elevation, flow speed and a cut through the shoal. Select it to open the full video.*

**Philipp Cierny and Riccardo Polo** · ETH Zürich · [Solving partial differential equations in parallel on GPUs](https://pde-on-gpu.vaw.ethz.ch/) · December 2026

## Try it

From the repository root, install the dependencies with Julia 1.10 or later. Then run the circular dam break on four CPU threads.

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. -t 4 scripts/dam_break.jl
```

The run prints minimum depth and volume drift and writes `videos/circular_dam_break.mp4`. For a run without recording, set `DO_VISU=false`. The [simulation guide](scripts/README.md#run-a-case) covers grid size, CUDA and Slurm.

## Two checks on the physics

The model tracks water depth and horizontal velocity over a fixed, frictionless bed. Depth lives at cell centres. Discharge crosses the faces between cells, so water leaving one cell enters its neighbour. The closed walls impose zero normal flow. Two simpler cases let us check what the circular animation alone cannot show.

| Planar dam break | Lake at rest |
| --- | --- |
| [![Planar dam break on a flat bed](videos/planar_dam_break.png)](videos/planar_dam_break.mp4) | [![Level free surface above a submerged shoal](videos/lake_at_rest.png)](videos/lake_at_rest.mp4) |
| A depth jump sends a rarefaction to the left and a bore to the right. Before wall reflections, both can be compared with Stoker’s exact solution. | Depth varies across the shoal while the free surface stays level. Any current developing from this initial state would reveal an error. |

## Accuracy and scaling

| Stoker depth profiles at *t* = 8 | Strong scaling on Daint GH200 |
| --- | --- |
| [![Depth profiles under mesh refinement against the analytical solution](numerical_validation/figures/stoker_v1_gpu/profiles_depth.png)](numerical_validation/README.md#results) | [![Base speedup on a fixed 8192 by 8192 grid](benchmarks/figures/gpu_strong_speedup.png)](benchmarks/README.md#gpu-strong-scaling) |

| Experiment | Measured result |
| --- | --- |
| **Stoker refinement**, 128² to 1024² | On the finest grid, relative L1 error is **0.102% in depth** and **0.410% in velocity**. Observed orders across the refinement pairs range from about 0.7 to 0.9. Serial and v1 CUDA agree to the precision shown. |
| **Single device**, whole timestep including CFL | On 64 CPU threads at 4096², CPU v2 takes **19.07 ms/step**, against **42.97 ms** for Base. On one GPU at 8192², Base updates **8.43 billion cells/s**, against **3.94 billion** for v1 in the size sweep. |
| **Strong scaling**, fixed 8192² grid | Four GPUs with communication hiding give Base **3.25×** its single-GPU speed. v1 reaches **8.05×** from a slower baseline. Base still takes **2.45 ms/step** against **2.65–2.66 ms** for v1. |
| **Weak scaling**, 4096² cells per GPU | At 16 GPUs, Base retains **89.9% efficiency** with communication hiding enabled and **83.8%** with it disabled. |

Performance figures use median timestep costs from seven repetitions per configuration. In the four-GPU traces, interior computation overlaps MPI calls in the selected 8192² cycle. At 1024² the selected cycle shows no visible overlap. The [benchmark guide](benchmarks/README.md#results) gives the timings and trace conditions for each comparison.

## Working with the repository

| To… | Open |
| --- | --- |
| Choose a flow, change its parameters or save a movie | [Simulation cases](scripts/README.md) |
| Follow one timestep or compare the solver variants | [Numerical method](src/README.md) |
| Reproduce the analytical comparison and error table | [Stoker validation](numerical_validation/README.md) |
| Replot the saved timings or submit a new scaling run | [Benchmarks](benchmarks/README.md) |
| Check a change on CPU, MPI or CUDA | [Test commands](tests/README.md) |

## Executable course guide

The [planar dam-break walkthrough](docs/planar_dam_break.jl) runs the serial solver and checks its final time, depth and volume. To read the rendered guide locally, run these commands from the repository root and open `docs/build/index.html`.

```bash
julia --project=docs -e 'using Pkg; Pkg.instantiate()'
julia --project=docs docs/make.jl
```

GitHub Actions builds the guide on pushes and pull requests. The downloadable `github-pages` artifact contains the HTML, executed Markdown and course slides. A push to the default branch publishes that same build after the Python and Julia tests pass. For the first deployment, select **Settings → Pages → Build and deployment → Source → GitHub Actions**. The **github-pages** environment links to the published guide. [Course documentation exercise](https://pde-on-gpu.vaw.ethz.ch/lecture11/)

## AI assistance

## **AI Assistance**

OpenAI Codex and Claude Code were used to support the development process, including the creation of bash scripts, benchmarking tools, and visualization scripts, as well as the verification of GitHub Actions workflows. They also assisted in understanding the numerical scheme and improving the clarity, structure, and completeness of the project documentation and README files.
