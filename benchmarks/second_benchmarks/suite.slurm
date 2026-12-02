#!/bin/bash -l
# CPU/CUDA benchmarks on Daint. Benchmark flags go AFTER the script path.
#SBATCH --job-name=swe_second
#SBATCH --output=swe_second.%j.out
#SBATCH --error=swe_second.%j.err
#SBATCH --nodes=1
#SBATCH --partition=normal
#SBATCH --constraint=gh&gpu
#SBATCH --hint=nomultithread
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=288
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=04:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
benchmark_python="${BENCHMARK_PYTHON:-python3}"
planner=benchmarks/second_benchmarks/benchmark_data.py
submission_args=("$@")
benchmark_args=()
output_dir=""
while (( $# )); do
    case "$1" in
        --output-dir)
            [[ $# -ge 2 && -n "${2:-}" && "${2:-}" != --* ]] || { echo "--output-dir requires a directory" >&2; exit 2; }
            output_dir=$2
            shift 2
            ;;
        --output-dir=*)
            output_dir=${1#*=}
            [[ -n "$output_dir" ]] || { echo "--output-dir requires a directory" >&2; exit 2; }
            shift
            ;;
        *) benchmark_args+=("$1"); shift ;;
    esac
done
set -- "${benchmark_args[@]}"
# Both commands work before sbatch, without Slurm, Julia or previous results.
for argument in "$@"; do
    if [[ "$argument" == --help || "$argument" == -h ]]; then
        "$benchmark_python" "$planner" plan "$@"
        printf '\nLauncher option: --output-dir PATH (new directory for this run)\n'
        exit 0
    elif [[ "$argument" == --dry-run ]]; then
        exec "$benchmark_python" "$planner" plan "$@"
    fi
done
: "${SLURM_JOB_ID:?Use sbatch, or --dry-run to inspect the plan locally}"
campaign_name=${SLURM_JOB_NAME:-benchmark}
campaign_name=${campaign_name//[^[:alnum:]_.-]/_}
out=${output_dir:-benchmarks/second_benchmarks/results/runs/${campaign_name}-${SLURM_JOB_ID}}
mkdir -p "$(dirname "$out")"
mkdir "$out" # Refuse to overwrite an existing job, including after requeue.
"$benchmark_python" "$planner" plan "$@" --out "$out/cases.tsv"

# Validate ALL cases against allocated resources before launching any process.
"$benchmark_python" - "$out/cases.tsv" <<'PY'
import csv, os, sys
cores = int(os.environ['SLURM_CPUS_ON_NODE'])
nodes = int(os.environ['SLURM_JOB_NUM_NODES'])
gpu_total = os.environ.get('SLURM_GPUS')
gpu_per_node = os.environ.get('SLURM_GPUS_ON_NODE') or os.environ.get('SLURM_GPUS_PER_NODE', '0')
# SLURM_GPUS is total when set; otherwise use the per-node count.
gpus = int(gpu_total) if gpu_total else int(gpu_per_node) * nodes
with open(sys.argv[1]) as handle:
    for case in csv.DictReader(handle, delimiter='\t'):
        ranks, threads = int(case['ranks']), int(case['threads'])
        if threads > cores or ranks > (cores // threads) * nodes:
            raise ValueError('Allocated resources do not fit {} ranks x {} threads'.format(ranks, threads))
        if case['backend'] == 'gpu' and int(case['gpus']) > gpus:
            raise ValueError('Case needs {} GPUs, allocation has {}; request --gpus-per-node=4 (or suitable GPU resources) before the script path'.format(case['gpus'], gpus))
PY

# CSCS exposes gh,gpu for Grace-Hopper nodes. No hostname is pinned.
# Check every allocated node as well, before any Julia benchmark starts.
echo "Checking NVIDIA Grace ARM / Neoverse-V2 CPUs on all allocated nodes"
hardware_report=$(srun --input=none --exact \
    --nodes="$SLURM_JOB_NUM_NODES" --ntasks="$SLURM_JOB_NUM_NODES" \
    --ntasks-per-node=1 --cpus-per-task=1 --cpu-bind=cores \
    bash -c '
        set -euo pipefail
        export LC_ALL=C
        architecture=$(uname -m)
        model=$(lscpu | sed -n "s/^Model name:[[:space:]]*//p")
        if [[ "$architecture" != aarch64 || ! "$model" =~ Neoverse[-[:space:]]V2 ]]; then
            echo "Incompatible CPU on $(hostname): architecture=$architecture model=$model; expected NVIDIA Grace ARM Neoverse-V2 on Daint GH200" >&2
            exit 1
        fi
        printf "%s: NVIDIA Grace / %s / %s\n" "$(hostname)" "$model" "$architecture"
    ' < /dev/null)
printf '%s\n' "$hardware_report"

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LC_ALL=C
{
    date -u
    printf 'arguments:'; printf ' %q' "${submission_args[@]}"; printf '\n'
    hostname
    printf 'Required node type: Daint GH200; required CPU: NVIDIA Grace ARM Neoverse-V2\n'
    printf '%s\n' "$hardware_report"
    if command -v lscpu >/dev/null; then lscpu; fi
    echo "Placement cap per node: ${SWE_RANKS_PER_NODE:-auto}; fixed nodes: ${SWE_FIXED_NODES:-auto}; NUMA binding: ${SWE_NUMA:-0}"
    git rev-parse HEAD || true
    git status --short || true
    scontrol show job "$SLURM_JOB_ID"
    sha256sum src/cpu_halo_overlap.jl src/ShallowWater2D*.jl scripts/parameters.jl scripts/initial_conditions.jl scripts/gpu_device.jl \
        benchmarks/second_benchmarks/benchmark.jl "$planner" \
        benchmarks/second_benchmarks/suite.slurm benchmarks/second_benchmarks/bind_numa.py Project.toml
    if [[ -f Manifest.toml ]]; then sha256sum Manifest.toml; fi
} > "$out/metadata.txt"

planned=$(( $(wc -l < "$out/cases.tsv") - 1 ))
completed=0
# Descriptor 3 keeps the plan independent of srun's input.
while IFS=$'\t' read -r -u 3 solver experiment nx ny ranks threads \
    steps warmup_steps warmup_runs repeats use_mpi hidden bw_x bw_y scenario \
    base_nx base_ny cfl lx ly backend gpus uenv view; do
    [[ "$solver" == solver ]] && continue
    export STEPS="$steps" WARMUP_STEPS="$warmup_steps" WARMUP_RUNS="$warmup_runs" REPEATS="$repeats"
    export USE_MPI="$use_mpi" HIDE_COMMUNICATION="$hidden" BW_X="$bw_x" BW_Y="$bw_y"
    export BENCHMARK_CASE="$scenario" BASE_NX="$base_nx" BASE_NY="$base_ny"
    export BENCHMARK_CFL="$cfl" BENCHMARK_LX="$lx" BENCHMARK_LY="$ly"
    export BENCHMARK_BACKEND="$backend"
    gpu_options=()
    if [[ "$backend" == gpu ]]; then
        export USE_GPU=true MPICH_GPU_SUPPORT_ENABLED=1 IGG_CUDAAWARE_MPI=1
        gpu_options=(--gpus-per-task=1 --gpu-bind=single:1)
    else
        export USE_GPU=false
    fi
    echo "[$((completed + 1))/$planned] $experiment $solver backend=$backend ${nx}x${ny} ranks=$ranks threads=$threads GPUs=$gpus hiding=$hidden"
    node_options=(--nodes="1-${SLURM_JOB_NUM_NODES}")
    slot=$threads
    wrapper=()
    if [[ ${SWE_NUMA:-0} == 1 ]]; then
        # Reserve an aligned slice of a Grace socket, then use exactly the
        # requested number of cores from one verified NUMA domain.
        if [[ $backend == gpu ]]; then slot=72
        else
            for slot in 1 2 3 4 6 8 9 12 18 24 36 72; do
                (( slot >= threads )) && break
            done
        fi
        (( slot >= threads )) || { echo "Too many threads for one Grace socket"; exit 1; }
        wrapper=("$benchmark_python" benchmarks/second_benchmarks/bind_numa.py "$threads")
    fi
    if [[ -n ${SWE_RANKS_PER_NODE:-} ]]; then
        nodes=$(( (ranks + SWE_RANKS_PER_NODE - 1) / SWE_RANKS_PER_NODE ))
        nodes=${SWE_FIXED_NODES:-$nodes}
        (( nodes >= 1 && nodes <= SLURM_JOB_NUM_NODES && ranks % nodes == 0 )) || exit 1
        local_ranks=$((ranks / nodes))
        (( local_ranks <= SWE_RANKS_PER_NODE && local_ranks * slot <= SLURM_CPUS_ON_NODE )) || exit 1
        node_options=(--nodes="$nodes" --ntasks-per-node="$local_ranks")
    fi
    profiler=()
    if [[ ${SWE_TRACE_GPU:-0} == 1 ]]; then
        [[ $backend == gpu ]] || { echo "CUDA tracing needs a GPU case"; exit 1; }
        profiler=(nsys profile --sample=none --cpuctxsw=none --trace=cuda,mpi --mpi-impl=mpich
                  -o "$out/trace-$((completed+1))-%q{SLURM_PROCID}")
    fi
    srun --kill-on-bad-exit=1 --input=none --uenv="$uenv" --view="$view" --exact \
        "${node_options[@]}" --distribution=block:block \
        --ntasks="$ranks" --cpus-per-task="$slot" --cpu-bind=cores \
        "${gpu_options[@]}" "${wrapper[@]}" "${profiler[@]}" \
        julia --project=. --startup-file=no -t "$threads" \
        benchmarks/second_benchmarks/benchmark.jl \
        "$solver" "$experiment" "$nx" "$ny" "$ranks" "$out/samples.csv" < /dev/null
    completed=$((completed + 1))
done 3< "$out/cases.tsv"
(( completed == planned )) || { echo "Incomplete launch: $completed/$planned" >&2; exit 1; }
echo "Completed $completed/$planned configurations"
echo "Samples: $out/samples.csv"
echo "Plot separately: python3 benchmarks/second_benchmarks/plot.py $out/samples.csv"
