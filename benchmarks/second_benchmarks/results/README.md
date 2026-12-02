# Final benchmark campaign

The retained campaign contains 618 configurations and 4,326 measured samples.
All runs use circular dam break, CFL 0.5, a 20 by 20 domain, 200 timed steps,
20 warm-up steps, two discarded runs and seven measured repetitions.

## Datasets

| Directory | Configurations | Description |
| --- | ---: | --- |
| `cpu/scaling` | 327 | Serial and CPU size sweeps, thread scaling, and strong/weak MPI scaling |
| `cpu/hybrid` | 36 | 288 cores/node using 72x4, 16x18 and 4x72 rank/thread layouts |
| `cpu/placement/one_node` | 12 | Four ranks on one node |
| `cpu/placement/two_nodes` | 12 | Four ranks on two nodes |
| `cpu/placement/four_nodes` | 12 | Four ranks on four nodes |
| `gpu/scaling` | 183 | Size sweeps and strong/weak scaling of base, v1 and experimental GPU_v2, 1..16 GPUs |
| `gpu/placement/one_node` | 12 | Four GPUs on one node |
| `gpu/placement/two_nodes` | 12 | Four GPUs on two nodes |
| `gpu/placement/four_nodes` | 12 | Four GPUs on four nodes |

Each dataset contains only its `samples.csv`. The nine CSVs are directly
readable by the generic plotter and keep every measured value and configuration
field at its original precision.

[provenance.md](provenance.md) is the single record for all source jobs. It
includes the source index and sample-row ranges, original metadata, commands,
hardware and allocation details, Git revisions, source hashes, NUMA/rank
placement, diagnostic messages and the two-node validation output. Separate
plans and rounded timing lines have been removed because the measured
configurations and precise timings are already stored in the CSVs. Launch-only
environment/view values and intended configuration counts are retained in the
provenance record.

The CPU scaling dataset includes the local campaign, combining the first 35
completed configurations from the interrupted job with 5, 8 and 24 configurations
from the recovery jobs. This covers the full 72-configuration local plan without
duplicates. The DNS failure and recovery context are recorded in provenance.md.
Ordinary CPU sweeps share one CSV; GPU size and scaling sweeps share another.

Node-placement datasets remain separate because their configuration columns
are identical while their node distributions differ. The hybrid dataset records
threads and ranks explicitly. GPU_v2 samples remain in the raw GPU datasets
as experimental evidence of its performance regressions.

## Figures

From the repository root:

```bash
python benchmarks/second_benchmarks/plot_results.py
```

The command writes PNG and PDF figures under `results/figures/`:

| Directory | Contents |
| --- | --- |
| `figures/cpu_local` | Size, strong/weak thread scaling, runtime and serial-relative speedup |
| `figures/cpu_mpi` | Strong MPI scaling, runtime and serial-relative speedup |
| `figures/cpu_weak` | Weak MPI efficiency and runtime |
| `figures/cpu_hybrid` | Runtime against threads/rank at fixed total core count |
| `figures/cpu_placement` | Runtime against node count at four fixed ranks |
| `figures/gpu` | Size, strong/weak MPI scaling, runtime and serial-relative speedup |
| `figures/gpu_placement` | Runtime against node count at four fixed GPUs |

The main GPU figures show base and v1. To inspect the experimental version,
write a separate set using `--include-experimental --out PATH`.
Use `--replace` to rebuild existing figures or `--formats png/pdf/svg` to select
formats. Serial baselines cover grids through 4096 squared; larger grids are
reported using runtime and solver-relative scaling.

For an individual dataset or custom selection, use the flag-driven plotter:

```bash
python benchmarks/second_benchmarks/plot.py \
    benchmarks/second_benchmarks/results/cpu/scaling/samples.csv

python benchmarks/second_benchmarks/plot.py \
    benchmarks/second_benchmarks/results/gpu/scaling/samples.csv \
    --solvers xpu xpu_v1 --plots strong weak --out figures_gpu
```

Runtime is the median across measured repeats, with interquartile shading.
Connecting lines are visual guides. Strong speedup uses each solver's one-rank
baseline. Comparisons against serial use identical grids and protocol. The
local thread sweeps include measurements from separate recovery allocations;
between-allocation variability is not represented by the repeat quartiles.
