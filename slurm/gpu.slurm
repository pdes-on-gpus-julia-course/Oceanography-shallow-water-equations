#!/bin/bash -l
#SBATCH --job-name=swe_gpu
#SBATCH --output=swe_gpu.%j.out
#SBATCH --error=swe_gpu.%j.err
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
export USE_GPU=true USE_MPI=false HIDE_COMMUNICATION=false
script="${1:-scripts/dam_break.jl}"
if (( $# > 0 )); then shift; fi
srun --uenv=julia/26.3:v1 --view=juliaup --gpu-bind=single:1 julia --project -t 1 "$script" "$@"
