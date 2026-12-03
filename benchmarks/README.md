# Benchmarks

Start with [second_benchmarks/README.md](second_benchmarks/README.md).
The [figure index](second_benchmarks/results/figures/README.md) links six main
figures and seven complementary analyses, each as an individual vector PDF.
Measurements and original Nsight reports are ordinary files under `results/`.

# Reproducible benchmarks

Open the **[figure index](results/figures/README.md)** for six main figures in
`core/` and seven complementary analyses in `analysis/`. Every figure is an
individual vector PDF, 7.2 x 4.5 inches, with embedded TrueType fonts and a
consistent scientific style. Axis labels and legends are checked against the
page margins before export. PNG and SVG are optional.

```bash
# Rebuild all retained-result figures without Julia or Nsight
python benchmarks/second_benchmarks/plot_results.py --replace

# Select one scientific comparison
python benchmarks/second_benchmarks/plot_results.py --select gpu_hiding_gain --out my_figures
```

The declarative [figures.json](figures.json) selects datasets, filters and plot
types. `plot_results.py` uses the general `plot.py` renderer and contains no
presentation-specific drawing code. The output `figures.json` records source
hashes, filters, summary and derived statistics, plotting code hashes and
Python/Matplotlib versions. Independent recheck passes remain separate.

## What the figures show

- Base reaches about **3.25x** strong speedup and **81% efficiency** on four
  GPUs at 8192 squared. Hiding saves **5.6-5.8%** in the two recheck passes.
- v1's one-GPU size/strong references were **17.01/23.08 ms** in the original
  campaign. Recheck references lie around **20.87-22.46 ms**; base remains
  near **7.96-7.98 ms**. v1's one-GPU repeat IQR is **3.3-6.3%**, versus
  **0.02-0.08%** for base's strong references. The slowdown's cause remains
  unresolved; the large relative speedup does not establish a faster solver.
- The original weak-scaling campaign retains about **90% efficiency** on
  16 GPUs with hiding and 4096 squared cells per GPU.
- The size sweep shows v1's cell throughput falling between 4096 and 8192
  squared, while base's continues to rise. This is whole-timestep throughput,
  including CFL work, rather than a measurement of memory bandwidth or FLOP/s.
- At 8064 squared and 288 CPU cores, CPU v2's best measured hybrid layout is
  **16 ranks x 18 threads**, at **18.73 ms/step**. Layout matters even at fixed
  core count. Separate node-placement allocations show modest differences;
  their repeat IQRs do not measure between-allocation uncertainty.
- Large-grid traces show interior GPU work overlapping host MPI halo calls.
  The small-grid trace shows no observable overlap and additional launches.
  Traces support a concurrency explanation; their timings are excluded from
  production speedups.

## Workflow

| Component | Responsibility |
| --- | --- |
| `benchmark_data.py` | Flag-driven planning, raw CSV validation and statistics; standard library only |
| `suite.slurm` | Daint allocation checks, launches, metadata, validation and automatic plots |
| `benchmark.jl` | One solver/backend/configuration per process; warm-up and repeated measurement |
| `plot.py` | Independent, general analysis of previously collected CSVs |
| `plot_results.py` + `figures.json` | Reproducible collections of selected comparisons |
| `scripts/plot_style.py` in the repository root | Shared vector-first export and visual style |
| `tools/` | NUMA binding, telemetry, Nsight capture and trace-table extraction |

The flag-driven planner/worker separation follows the earlier infrastructure
(Git revision `32014d6`), reusing the current measurement and CSV code. Completed
unprofiled passes now automatically produce standard PDF figures. Use
`--plots TYPE ...` to choose them or `--no-plots` to postpone plotting.

For campaign flags, cluster commands, independent regeneration and extension,
see **[docs/RUNNING.md](docs/RUNNING.md)**. Planning and analysis work locally;
the Slurm launcher explicitly targets Daint GH200/Grace nodes.

## Retained data and limitations

| Location | Contents |
| --- | --- |
| `results/cpu/`, `results/gpu/` | Nine original CSVs: 618 configurations, 4,326 samples |
| `results/recheck/` | Two 84-sample passes, metadata/log, audit and one-GPU telemetry |
| `results/profiling/` | Instrumented samples, compact trace tables, metadata/logs and warnings |
| `results/profiling/reports/` | 16 original `.nsys-rep` files, directly openable |
| `results/provenance.md` | Original campaign commands, hardware, revisions and placement |
| `results/figures/` | Rebuildable PDF collection, index and figure provenance |

Raw results are unchanged. No archive extraction is required. Future runs go
to ignored `results/runs/`; optional Nsight exports go to `results/.cache/`.

Medians and inclusive IQRs describe repeated measurements, not confidence
intervals. Normalized bands hold that pass's measured reference median fixed;
the one-worker normalized value is exactly one (100% efficiency). ON curves
start at the measured one-worker OFF reference. CPU local points and placement
datasets can come from separate allocations. No causal cache, bandwidth or
FLOP/s claim is supported by the saved data.

Nsight warned about driver 13.2 / tracing libraries 12.9 compatibility and
possibly missing events. Expected kernel counts and 200 CFL Allreduces per
rank are present; `results/profiling/warnings.csv` retains the warnings.
The rank-0 timelines select a cycle nearest the case median and show host MPI
call intervals rather than network transfer durations.

The timing job completed both valid passes with Slurm exit 0:0, but its original
closing marker stayed RUNNING after a checkout update during execution.
`results/recheck/audit.json` records that discrepancy and source hashes; no
completion marker has been manufactured.
