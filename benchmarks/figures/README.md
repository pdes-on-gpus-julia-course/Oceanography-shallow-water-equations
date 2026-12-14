# Benchmark figures

Each figure has a vector PDF and a PNG preview by default. Regeneration writes source
paths, SHA-256 hashes, selectors and plotted statistics to the generated
`figures.json` (ignored by Git). No datasets or
independent passes are pooled. The default page size is 7.2 x 4.5 inches.

| Figure | What it shows |
| --- | --- |
| [CPU thread runtime](cpu_thread_runtime.pdf) | How do CPU solver runtimes change with thread count? |
| [CPU MPI runtime](cpu_mpi_runtime.pdf) | How does fixed-grid runtime scale across CPU MPI ranks at four threads per rank? |
| [GPU strong speedup](gpu_strong_speedup.pdf) | Are the base solver's strong speedup and hiding benefit reproducible across passes? |
| [GPU recheck runtime](gpu_recheck_runtime.pdf) | Does v1's large relative speedup translate to lower absolute runtime? One-GPU points are the measured OFF references; higher GPU counts use hiding ON. The cause of the v1 one-GPU slowdown is not established. |
| [GPU weak efficiency](gpu_weak_efficiency.pdf) | How much weak-scaling efficiency is retained with fixed cells per GPU? Original campaign, separate from the same-node recheck. |
| [halo overlap](halo_overlap.pdf) | Do interior GPU kernels overlap host MPI halo calls? Four GPUs; representative rank-0 cycles nearest the case median. Driver/tracing compatibility warnings apply. Do not infer speedup or bandwidth from profiled durations. |
| [GPU size throughput](gpu_size_throughput.pdf) | At what grid sizes does whole-timestep cell throughput saturate or regress? Cell updates per second include CFL computation and all numerical phases; this is neither memory bandwidth nor FLOP/s. |
| [GPU hiding gain](gpu_hiding_gain.pdf) | What fraction of runtime does hiding save for each solver and GPU count? Bands use corner bounds of the OFF and ON interquartile ranges, not confidence intervals. |
| [GPU repeat variability](gpu_repeat_variability.pdf) | Is v1's one-GPU baseline more variable than multi-GPU runs? Relative IQR is 100*(Q75-Q25)/median; each seven-repeat pass remains separate. |
| [one GPU baseline consistency](one_gpu_baseline_consistency.pdf) | Do size and one-rank strong-scaling baselines agree within and across campaigns? The original campaign label and the two recheck pass labels denote independent measurements, not pooled repetitions. |
| [CPU hybrid layout](cpu_hybrid_layout.pdf) | Which MPI-rank/thread split is faster at a fixed total of 288 CPU cores? |
| [GPU node placement](gpu_node_placement.pdf) | What is the cost of spreading four GPUs over one, two or four nodes? These are separate allocations. Repeat IQRs do not quantify between-allocation variability. |
| [halo overlap small](halo_overlap_small.pdf) | Is GPU/MPI overlap visible when subdomains are small? Four GPUs. No observable kernel/MPI overlap in the selected small-grid cycle. Hiding introduces additional kernel launches. The same profiling compatibility limitations apply. |

Runtime is the median of measured repetitions; bands show inclusive IQRs.
Normalized bands hold the measured reference median fixed. Hiding bands use
OFF/ON IQR corner bounds. These are descriptive ranges, not confidence intervals.
One-worker points on hiding-ON curves use the measured hiding-OFF reference.
Cell-update throughput includes the whole timed timestep. No memory-traffic or
floating-point operation measurements exist to justify GB/s or FLOP/s plots.
Nsight traces are qualitative concurrency evidence; profiled durations are
excluded from production speedups.
