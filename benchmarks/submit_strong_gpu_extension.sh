#!/usr/bin/env bash
# Run from a cluster login node:
#   bash benchmarks/submit_strong_gpu_extension.sh --dry-run
#   bash benchmarks/submit_strong_gpu_extension.sh
# Optional account override: SWE_ACCOUNT=... bash benchmarks/submit_strong_gpu_extension.sh
# Results: benchmarks/runs/swe_strong_gpu_extension-JOBID/samples.csv
# Protocol matches the retained GPU campaigns. Only 8/16-GPU cases are measured.
set -euo pipefail

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo_root"

benchmark_args=(
    --backend gpu
    --solvers xpu xpu_v1
    --experiments strong_mpi
    --strong-nx 8192 --strong-ny 8192
    --ranks 8 16
    --gpu-threads-per-rank 1
    --mpi --hide-communication both
    --boundary-width 8 2
    --case circular_dam_break --cfl 0.5 --lx 20 --ly 20
    --steps 200 --warmup-steps 20 --warmup-runs 2 --repeats 7
    --uenv julia/26.3:v1 --view juliaup
    --no-plots
)

if [[ $# == 1 && $1 == --dry-run ]]; then
    exec bash benchmarks/suite.slurm "${benchmark_args[@]}" --dry-run
fi
if (( $# != 0 )); then
    echo "Usage: bash benchmarks/submit_strong_gpu_extension.sh [--dry-run]" >&2
    exit 2
fi

# Pack four ranks per node: 8 GPUs use two nodes; 16 GPUs use four nodes.
# Each rank gets one GPU. Clear placement overrides inherited from other jobs.
export SWE_RANKS_PER_NODE=4
unset SWE_FIXED_NODES
export SWE_PASSES=1

exec sbatch \
    --uenv-passthrough=ignore \
    --account="${SWE_ACCOUNT:-pde-on-gpu-2026}" \
    --job-name=swe_strong_gpu_extension \
    --nodes=4 --ntasks=16 --ntasks-per-node=4 \
    --cpus-per-task=1 --gpus-per-node=4 \
    --time=01:00:00 \
    benchmarks/suite.slurm "${benchmark_args[@]}"
