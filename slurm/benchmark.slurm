#!/bin/bash -l
#SBATCH --job-name=swe_benchmark
#SBATCH --output=swe_benchmark.%j.out
#SBATCH --error=swe_benchmark.%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
mode="${1:?Usage: sbatch [resources] slurm/benchmark.slurm cpu or gpu}"
threads="${SLURM_CPUS_PER_TASK:?Set --cpus-per-task}"
export NX="${NX:-1024}" NY="${NY:-1024}" NT="${NT:-100}"
export DO_VISU=false
export SOLVER_VERSION="${SOLVER_VERSION:-base}"
case "$SOLVER_VERSION" in
    base) test_script=tests/runtests.jl ;;
    v1) test_script=tests/runtests_v1.jl ;;
    *) echo 'SOLVER_VERSION must be base or v1' >&2; exit 1 ;;
esac
export TEST_NY="${TEST_NY:-$((12 * SLURM_NTASKS))}"
out="benchmarks/${SLURM_JOB_ID}"
mkdir -p "$out"
# The allocation, account and partition/constraint are supplied to sbatch by the user.
# srun overrides the task counts for the one-process measurements in this allocation.
launch_one() {
    srun --uenv=julia/26.3:v1 --view=juliaup -n1 --ntasks-per-node=1 julia --project -t "$1" "$2"
}
export USE_GPU=false USE_MPI=false HIDE_COMMUNICATION=false
launch_one 1 "$test_script"
launch_one "$threads" "$test_script"
if [[ "$mode" == gpu ]]; then
    export MPICH_GPU_SUPPORT_ENABLED=1 IGG_CUDAAWARE_MPI=1 USE_GPU=true
    launch_one 1 "$test_script"
    export USE_MPI=true
    launch_one 1 "$test_script"
    srun --uenv=julia/26.3:v1 --view=juliaup julia --project -t 1 "$test_script"
    export HIDE_COMMUNICATION=true
    srun --uenv=julia/26.3:v1 --view=juliaup julia --project -t 1 "$test_script"
elif [[ "$mode" != cpu ]]; then
    echo 'Mode must be cpu or gpu' >&2
    exit 1
fi
# No timings are collected until every available correctness configuration passes.
export USE_GPU=false USE_MPI=false HIDE_COMMUNICATION=false
export BENCHMARK_CSV="$out/cpu1.csv"
launch_one 1 benchmarks/benchmark.jl
export BENCHMARK_CSV="$out/cpu_threads.csv"
launch_one "$threads" benchmarks/benchmark.jl
# Comparison scripts take several positional arguments, so launch them directly.
srun --uenv=julia/26.3:v1 --view=juliaup -n1 --ntasks-per-node=1 julia --project benchmarks/compare_benchmarks.jl "$out/cpu1.csv" "$out/cpu_threads.csv"
if [[ "$mode" == gpu ]]; then
    export USE_GPU=true BENCHMARK_CSV="$out/gpu1.csv"
    launch_one 1 benchmarks/benchmark.jl
    export USE_MPI=true BENCHMARK_CSV="$out/gpu_mpi.csv"
    srun --uenv=julia/26.3:v1 --view=juliaup julia --project -t 1 benchmarks/benchmark.jl
    export HIDE_COMMUNICATION=true BENCHMARK_CSV="$out/gpu_hidden.csv"
    srun --uenv=julia/26.3:v1 --view=juliaup julia --project -t 1 benchmarks/benchmark.jl
    srun --uenv=julia/26.3:v1 --view=juliaup -n1 --ntasks-per-node=1 julia --project benchmarks/compare_benchmarks.jl "$out/gpu1.csv" "$out/gpu_mpi.csv" "$out/gpu_hidden.csv"
    srun --uenv=julia/26.3:v1 --view=juliaup -n1 --ntasks-per-node=1 julia --project benchmarks/compare_benchmarks.jl "$out/cpu1.csv" "$out/gpu1.csv"
fi
