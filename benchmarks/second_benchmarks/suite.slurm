#!/bin/bash -l
# CPU benchmarks on Daint GH200 nodes (NVIDIA Grace); supply your account.
#SBATCH --job-name=swe_second
#SBATCH --output=swe_second.%j.out
#SBATCH --error=swe_second.%j.err
#SBATCH --nodes=1
#SBATCH --constraint=gpu
#SBATCH --hint=nomultithread
# Reserve the whole node; each srun sets its own ranks and threads independently.
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=288
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=01:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"

# Edit these lists or override through sbatch --export=ALL,...
read -ra sizes <<< "${SIZES:-128 256 512 1024 2048}"
read -ra thread_counts <<< "${THREAD_COUNTS:-1 2 4 8}"
read -ra rank_counts <<< "${RANK_COUNTS:-1 2 4}"
read -ra solvers <<< "${SOLVERS:-serial base v1 v2}"
parallel_solvers=()
for solver in "${solvers[@]}"; do
    case "$solver" in
        serial) ;;
        base|v1|v2) parallel_solvers+=("$solver") ;;
        *) echo "Unknown solver: $solver" >&2; exit 1 ;;
    esac
done
(( ${#parallel_solvers[@]} > 0 )) || { echo "Select at least one parallel solver" >&2; exit 1; }
fixed_threads="${FIXED_THREADS:-4}"
strong_n="${STRONG_N:-1024}"
weak_n="${WEAK_N:-512}"
export STEPS="${STEPS:-100}" WARMUP_STEPS="${WARMUP_STEPS:-10}"
export WARMUP_RUNS="${WARMUP_RUNS:-2}" REPEATS="${REPEATS:-7}"
export USE_GPU=false USE_MPI=true HIDE_COMMUNICATION=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export LC_ALL=C
# All kernels run on the Grace CPU, even though Slurm selects a GPU-equipped node.
# Keep the uenv/view already used by this repository configurable.
uenv="${JULIA_UENV:-julia/26.3:v1}"
view="${JULIA_VIEW:-juliaup}"
out="benchmarks/second_benchmarks/results/${SLURM_JOB_ID}"
mkdir -p "$(dirname "$out")"
mkdir "$out" # Refuse reuse of any previous job directory.

positive() { [[ "$1" =~ ^[1-9][0-9]*$ ]] || { echo "Expected positive integer: $1" >&2; exit 1; }; }
for value in "${sizes[@]}" "${thread_counts[@]}" "${rank_counts[@]}" \
             "$fixed_threads" "$strong_n" "$weak_n" "$STEPS" "$WARMUP_STEPS" "$WARMUP_RUNS" "$REPEATS"; do
    positive "$value"
done
(( REPEATS >= 4 )) || { echo "REPEATS must be >= 4" >&2; exit 1; }
[[ " ${thread_counts[*]} " == *" 1 "* && " ${rank_counts[*]} " == *" 1 "* ]] || {
    echo "Both scaling lists must include the baseline 1" >&2; exit 1;
}
for r in "${rank_counts[@]}"; do
    (( strong_n % r == 0 && strong_n / r >= 3 )) || {
        echo "STRONG_N must be divisible by each rank count, with >=3 rows/rank" >&2; exit 1;
    }
done

# Weak scaling: factor workers into a nearly square integer rectangle.
# Exactly nx*ny = WEAK_N^2 * workers, without sqrt rounding.
weak_grid() {
    local workers="$1" a=1 d
    for ((d=1; d*d<=workers; d++)); do
        (( workers % d != 0 )) || a="$d"
    done
    weak_nx=$((weak_n * a))
    weak_ny=$((weak_n * (workers / a)))
}
for r in "${rank_counts[@]}"; do
    weak_grid "$r"
    (( weak_ny % r == 0 && weak_ny / r >= 3 )) || {
        echo "WEAK_N incompatible with rank count $r for the slab solver" >&2; exit 1;
    }
done
# Daint nodes are homogeneous. Check each actual step against allocated cores,
# rather than multiplying max(ranks) by max(threads) from independent sweeps.
cores_per_node="${SLURM_CPUS_ON_NODE:?Missing allocated CPU count}"
nodes="${SLURM_JOB_NUM_NODES:?Missing allocated node count}"
for t in "${thread_counts[@]}" "$fixed_threads"; do
    (( t <= cores_per_node )) || { echo "$t threads do not fit on a node with $cores_per_node allocated cores" >&2; exit 1; }
done
for r in "${rank_counts[@]}"; do
    (( r <= (cores_per_node / fixed_threads) * nodes )) || {
        echo "$r ranks x $fixed_threads threads exceed the allocated node capacity" >&2; exit 1;
    }
done

{
    date -u
    git rev-parse HEAD
    git status --short
    printf 'uenv=%s view=%s\n' "$uenv" "$view"
    printf 'solvers=%s\n' "${solvers[*]}"
    printf 'sizes=%s threads=%s ranks=%s fixed_threads=%s strong_n=%s weak_n=%s\n' \
        "${sizes[*]}" "${thread_counts[*]}" "${rank_counts[*]}" "$fixed_threads" "$strong_n" "$weak_n"
    printf 'steps=%s warmup_steps=%s warmup_runs=%s repeats=%s\n' "$STEPS" "$WARMUP_STEPS" "$WARMUP_RUNS" "$REPEATS"
    scontrol show job "$SLURM_JOB_ID"
} > "$out/metadata.txt"
{
    hostname
    lscpu
} > "$out/hardware.txt"
sha256sum src/ShallowWater2D*.jl scripts/parameters.jl scripts/initial_conditions.jl \
    benchmarks/second_benchmarks/benchmark.jl benchmarks/second_benchmarks/run_case.sh \
    Project.toml > "$out/source.sha256"
if [[ -f Manifest.toml ]]; then sha256sum Manifest.toml >> "$out/source.sha256"; fi

source benchmarks/second_benchmarks/run_case.sh

for n in "${sizes[@]}"; do
    for solver in "${solvers[@]}"; do run_case "$solver" size "$n" "$n" 1 1; done
done
for t in "${thread_counts[@]}"; do
    weak_grid "$t"
    for solver in "${parallel_solvers[@]}"; do
        run_case "$solver" strong_threads "$strong_n" "$strong_n" 1 "$t"
        run_case "$solver" weak_threads "$weak_nx" "$weak_ny" 1 "$t"
    done
done
for r in "${rank_counts[@]}"; do
    weak_grid "$r"
    for solver in "${parallel_solvers[@]}"; do
        run_case "$solver" strong_mpi "$strong_n" "$strong_n" "$r" "$fixed_threads"
        run_case "$solver" weak_mpi "$weak_nx" "$weak_ny" "$r" "$fixed_threads"
    done
done
echo "Samples: $out/samples.csv"
