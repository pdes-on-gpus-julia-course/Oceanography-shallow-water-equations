#!/bin/bash -l
#SBATCH --job-name=swe_cpu
#SBATCH --output=swe_cpu.%j.out
#SBATCH --error=swe_cpu.%j.err
#SBATCH --ntasks=1
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
export USE_GPU=false USE_MPI=false HIDE_COMMUNICATION=false
script="${1:-scripts/dam_break.jl}"
if (( $# > 0 )); then shift; fi
srun --uenv=julia/26.3:v1 --view=juliaup julia --project -t "${SLURM_CPUS_PER_TASK:?Set --cpus-per-task}" "$script" "$@"
