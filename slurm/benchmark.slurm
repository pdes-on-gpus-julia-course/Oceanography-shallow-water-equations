#!/bin/bash -l
# Compatibility entry point for the current flag-driven benchmark suite.
#SBATCH --job-name=swe_benchmark
#SBATCH --output=swe_benchmark.%j.out
#SBATCH --error=swe_benchmark.%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
# Optional old positional mode; all other options are the suite's flags.
mode_options=()
if [[ "${1:-}" == cpu || "${1:-}" == gpu ]]; then
    mode_options=(--backend "$1")
    shift
fi
exec bash benchmarks/second_benchmarks/suite.slurm "${mode_options[@]}" "$@"
