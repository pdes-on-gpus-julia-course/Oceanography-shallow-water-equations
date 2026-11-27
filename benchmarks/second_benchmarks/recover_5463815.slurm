#!/bin/bash -l
# Temporary recovery of campaign 5463815. Submit from the repository root.
#SBATCH --job-name=swe_recover
#SBATCH --output=swe_recover.%A_%a.out
#SBATCH --error=swe_recover.%A_%a.err
#SBATCH --account=pde-on-gpu-2026
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --constraint=gpu
#SBATCH --hint=nomultithread
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=288
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=04:00:00
#SBATCH --array=0-10%1
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
base=benchmarks/second_benchmarks
original="$base/results/5463815"
out="$base/results/recovery_5463815/${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"

# Source contents, rather than HEAD, must match the original run.
git diff --exit-code 75cef6bb51543a363f774eaabac8cfcaf8c420fc -- src scripts Project.toml
diff --strip-trailing-cr "$base/benchmark.jl" "$original/benchmark.jl"
diff --strip-trailing-cr Project.toml "$original/Project.toml"
[[ "${SLURM_JOB_NUM_NODES}" == 1 && "${SLURM_CPUS_ON_NODE}" == 288 ]]
mkdir -p "$out"
[[ ! -e "$out/samples.csv" ]] || { echo "Existing samples: refusing to append" >&2; exit 1; }

export STEPS=200 WARMUP_STEPS=20 WARMUP_RUNS=2 REPEATS=9
export USE_GPU=false USE_MPI=true HIDE_COMMUNICATION=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
uenv=julia/26.3:v1
view=juliaup
python3 "$base/recover_5463815.py" plan --group "$SLURM_ARRAY_TASK_ID" > "$out/cases.tsv"
{
    date -u
    git rev-parse HEAD
    git status --short
    printf 'parent_job=5463815 uenv=%s view=%s\n' "$uenv" "$view"
    echo 'steps=200 warmup_steps=20 warmup_runs=2 repeats=9'
    scontrol show job "$SLURM_JOB_ID"
} > "$out/metadata.txt"
{ hostname; lscpu; } > "$out/hardware.txt"
cp "$base/benchmark.jl" "$base/recover_5463815.slurm" "$base/recover_5463815.py" Project.toml "$out/"
if [[ -f Manifest.toml ]]; then cp Manifest.toml "$out/"; fi

# Verify the versions actually selected by juliaup and MPI before measuring.
srun --uenv="$uenv" --view="$view" --exact \
    --nodes=1 --distribution=block:block --ntasks=1 --cpus-per-task=1 --cpu-bind=cores \
    julia --project=. --startup-file=no -t 1 -e \
    'using MPI; @assert VERSION == v"1.12.7"; @assert Sys.ARCH == :aarch64; @assert Sys.CPU_NAME == "neoverse-v2"; @assert occursin("CRAY MPICH version 8.1.32.110", MPI.Get_library_version()); println("Recovery environment verified")'

while read -r solver experiment nx ny ranks threads; do
    srun --uenv="$uenv" --view="$view" --exact \
        --nodes="1-${SLURM_JOB_NUM_NODES}" --distribution=block:block \
        --ntasks="$ranks" --cpus-per-task="$threads" --cpu-bind=cores \
        julia --project=. --startup-file=no -t "$threads" \
        "$base/benchmark.jl" \
        "$solver" "$experiment" "$nx" "$ny" "$ranks" "$out/samples.csv" < /dev/null
done < "$out/cases.tsv"
# Check completeness even when all srun commands exited successfully.
expected_lines=$((1 + 9 * $(wc -l < "$out/cases.tsv")))
actual_lines=$(wc -l < "$out/samples.csv")
[[ "$actual_lines" -eq "$expected_lines" ]] || {
    echo "Incomplete recovery: expected $expected_lines CSV lines, got $actual_lines" >&2
    exit 1
}
echo "Samples: $out/samples.csv"

