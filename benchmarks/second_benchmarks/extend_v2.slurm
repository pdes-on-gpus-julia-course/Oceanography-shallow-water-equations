#!/bin/bash -l
# Replay only missing v2 configurations from the measured comparison campaign.
#SBATCH --job-name=swe_v2
#SBATCH --output=swe_v2.%j.out
#SBATCH --error=swe_v2.%j.err
#SBATCH --nodes=1
#SBATCH --constraint=gpu
#SBATCH --hint=nomultithread
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=288
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=04:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
[[ "${SLURM_JOB_NUM_NODES:?}" == 1 ]] || { echo "Historical campaign is intra-node; request one node" >&2; exit 1; }

# Pass baseline and any later disjoint CSVs as positional arguments to sbatch.
# Complete target configurations already in these inputs will be skipped.
if (( $# == 0 )); then
    set -- benchmarks/second_benchmarks/results/5463815/samples.csv
fi
uenv="${JULIA_UENV:-julia/26.3:v1}"
view="${JULIA_VIEW:-juliaup}"
export USE_GPU=false USE_MPI=true HIDE_COMMUNICATION=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export LC_ALL=C
out="benchmarks/second_benchmarks/results/${SLURM_JOB_ID}"
mkdir -p "$(dirname "$out")"
mkdir "$out" # Never reuse a job directory, even on requeue.

hostname > "$out/hardware.txt"
lscpu >> "$out/hardware.txt"
{
    date -u
    git rev-parse HEAD
    git status --short
    printf 'uenv=%s view=%s\n' "$uenv" "$view"
    printf 'solver=v2 template=v1 hiding=false backend=CPU\n'
    scontrol show job "$SLURM_JOB_ID"
} > "$out/metadata.txt"
sha256sum src/ShallowWater2D_xPU_MPI_v2.jl scripts/parameters.jl \
    scripts/initial_conditions.jl benchmarks/second_benchmarks/benchmark.jl \
    benchmarks/second_benchmarks/run_case.sh Project.toml > "$out/source.sha256"
if [[ -f Manifest.toml ]]; then sha256sum Manifest.toml >> "$out/source.sha256"; fi

read -ra experiments <<< "${EXPERIMENTS:-size strong_threads strong_mpi weak_threads weak_mpi}"
python3 benchmarks/second_benchmarks/plan_extension.py "$@" \
    --solver v2 --template v1 --experiments "${experiments[@]}" --out "$out/cases.tsv"

# Validate recorded hardware/uenv against this allocation before measuring.
python3 - "$out" "$@" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, 'benchmarks/second_benchmarks')
from benchmark_data import source_info
current = source_info(Path(sys.argv[1]) / 'cases.tsv')
for path in sys.argv[2:]:
    old = source_info(path)
    if not old['hardware']:
        raise ValueError(f'Missing hardware provenance for {path}')
    if old['hardware'] != current['hardware']:
        raise ValueError(f'Different CPU/topology from {path}')
    if old['environment'] and old['environment'] != current['environment']:
        raise ValueError(f'Different uenv/view from {path}')
    if old['nodes'] is not None and old['nodes'] != 1:
        raise ValueError(f'Expected historical single-node campaign: {path}')
PY

source benchmarks/second_benchmarks/run_case.sh
planned=$(( $(wc -l < "$out/cases.tsv") - 1 ))
completed=0
# Read the plan on a dedicated descriptor, independently of srun's stdin.
while IFS=$'\t' read -r -u 3 solver experiment nx ny ranks threads steps warmup_steps warmup_runs repeats; do
    [[ "$solver" == solver ]] && continue # TSV header.
    (( threads <= SLURM_CPUS_ON_NODE && ranks * threads <= SLURM_CPUS_ON_NODE )) || {
        echo "Case exceeds allocated cores: $ranks ranks x $threads threads" >&2; exit 1;
    }
    # Read the exact protocol from the historical CSV, ignoring shell defaults.
    export STEPS="$steps" WARMUP_STEPS="$warmup_steps" WARMUP_RUNS="$warmup_runs" REPEATS="$repeats"
    run_case "$solver" "$experiment" "$nx" "$ny" "$ranks" "$threads"
    completed=$((completed + 1))
done 3< "$out/cases.tsv"
(( completed == planned )) || {
    echo "Incomplete launch: completed $completed of $planned configurations" >&2; exit 1;
}
echo "Completed $completed/$planned configurations"
echo "New samples (if any cases were missing): $out/samples.csv"
