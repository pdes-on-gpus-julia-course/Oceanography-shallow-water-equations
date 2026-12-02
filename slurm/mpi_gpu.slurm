#!/bin/bash -l
#SBATCH --job-name=swe_mpi_gpu
#SBATCH --output=swe_mpi_gpu.%j.out
#SBATCH --error=swe_mpi_gpu.%j.err
#SBATCH --gpus-per-task=1
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
: "${SLURM_NTASKS:?Set --ntasks and --ntasks-per-node}"
script="${1:-scripts/dam_break.jl}"
if (( $# > 0 )); then shift; fi
# The simulation cases load the slab solver; Cartesian test grids are automatic.
if [[ "$script" == scripts/* ]]; then
    : "${NY:?Set global NY divisible by the MPI task count for the slab simulation}"
fi
export USE_GPU=true USE_MPI=true
export HIDE_COMMUNICATION="${HIDE_COMMUNICATION:-false}"
export MPICH_GPU_SUPPORT_ENABLED=1 IGG_CUDAAWARE_MPI=1
srun --uenv=julia/26.3:v1 --view=juliaup --gpu-bind=single:1 julia --project -t 1 "$script" "$@"
