#!/bin/bash -l
# Submit from the repository root. The two modes use separate allocations/outputs.
#SBATCH --job-name=swe_gpu_recheck
#SBATCH --output=swe_gpu_recheck.%j.out
#SBATCH --error=swe_gpu_recheck.%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=288
#SBATCH --gpus-per-node=4
#SBATCH --partition=normal
#SBATCH --constraint=gh&gpu
#SBATCH --hint=nomultithread
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=02:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mode=${1:-timings}
if (( $# )); then shift; fi
[[ $# == 0 || ( $# == 1 && $1 == --dry-run ) ]] || {
    echo "Usage: gpu_recheck.slurm timings|profile-check|profiles [--dry-run]" >&2; exit 2;
}
export SWE_NUMA=1 SWE_RANKS_PER_NODE=4 SWE_FIXED_NODES=1
export SWE_GPU_DIAGNOSTICS=1 SWE_PROFILE_SAMPLE=1
common=(--backend gpu --mpi --steps 200 --warmup-steps 20 --warmup-runs 2
        --case circular_dam_break --cfl 0.5 --lx 20 --ly 20)
case "$mode" in
    timings)
        export SWE_TRACE_GPU=0 SWE_PASSES=2
        selection=(--solvers xpu xpu_v1 --experiments size strong_mpi --nx 8192
                   --strong-nx 8192 --ranks 1 2 4 --hide-communication both --repeats 7)
        parent=benchmarks/second_benchmarks/results/runs/timings
        ;;
    profiles)
        export SWE_TRACE_GPU=1 SWE_PASSES=1
        selection=(--solvers xpu --experiments strong_mpi --strong-nx 1024 8192
                   --ranks 4 --hide-communication both --repeats 4)
        parent=benchmarks/second_benchmarks/results/runs/profiles
        ;;
    profile-check)
        export SWE_TRACE_GPU=1 SWE_PASSES=1
        selection=(--solvers xpu --experiments strong_mpi --strong-nx 1024
                   --ranks 4 --hide-communication off --repeats 4)
        parent=benchmarks/second_benchmarks/results/runs/profile-check
        ;;
    *) echo "Usage: gpu_recheck.slurm timings|profile-check|profiles [--dry-run]" >&2; exit 2 ;;
esac
if [[ ${1:-} == --dry-run ]]; then
    echo "Mode: $mode; passes: $SWE_PASSES; trace: $SWE_TRACE_GPU; one node / four GPUs" >&2
    exec bash benchmarks/second_benchmarks/suite.slurm "${common[@]}" "${selection[@]}" --dry-run
fi
: "${SLURM_JOB_ID:?Submit with sbatch, or use --dry-run}"
exec bash benchmarks/second_benchmarks/suite.slurm "${common[@]}" "${selection[@]}" \
    --output-dir "$parent/$SLURM_JOB_ID"
