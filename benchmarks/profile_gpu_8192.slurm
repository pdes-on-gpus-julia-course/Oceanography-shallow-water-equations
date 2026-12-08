#!/bin/bash -l
#SBATCH --job-name=swe_profile_8192
#SBATCH --output=swe_profile_8192.%j.out
#SBATCH --nodes=1
#SBATCH --partition=normal
#SBATCH --constraint=gh&gpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus-per-node=1
#SBATCH --hint=nomultithread
#SBATCH --time=00:45:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
out="benchmarks/runs/profile-8192-${SLURM_JOB_ID:?}"
mkdir -p benchmarks/runs
mkdir "$out"
export USE_GPU=true USE_MPI=true HIDE_COMMUNICATION=false BENCHMARK_BACKEND=gpu
export MPICH_GPU_SUPPORT_ENABLED=1 IGG_CUDAAWARE_MPI=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export BENCHMARK_CASE=circular_dam_break BENCHMARK_CFL=0.5 BENCHMARK_LX=20 BENCHMARK_LY=20
export BASE_NX=8192 BASE_NY=8192 BW_Y=2 STEPS=200 WARMUP_STEPS=20 WARMUP_RUNS=2 REPEATS=7
# Keep the profiler's kernel names readable in redirected output.
export COLUMNS=360
for solver in base v1; do
    export BW_X=8
    if [[ $solver == v1 ]]; then export BW_X=2; fi
    echo "Profiling $solver -> $out/$solver.log"
    srun --uenv=julia/26.3:v1 --view=juliaup --exact --cpu-bind=cores \
        --gpus-per-task=1 --gpu-bind=single:1 \
        julia --project=. --startup-file=no --color=no -t 1 benchmarks/profile_gpu_8192.jl \
        "$solver" strong_mpi 8192 8192 1 "$out/samples.csv" > "$out/$solver.log" 2>&1
done
python3 - "$out/samples.csv" <<'PY'
import csv
import statistics
import sys

with open(sys.argv[1]) as handle:
    rows = list(csv.DictReader(handle))
times = {}
for solver in ("base", "v1"):
    times[solver] = statistics.median(float(r["runtime_s"]) * 1000 / int(r["steps"])
                                      for r in rows if r["solver"] == solver)
    print(f"{solver} median: {times[solver]:.3f} ms/step")
print(f"v1/base: {times['v1'] / times['base']:.2f}x")
PY
grep '^PHASES ' "$out/base.log" "$out/v1.log"
