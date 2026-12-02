#!/usr/bin/env bash
# Run from the repository root on Daint.
set -euo pipefail
dir=benchmarks/second_benchmarks
backend=${1:?usage: bash final_campaign.sh cpu|gpu [--dry-run]}
case "$backend" in
    cpu) solvers=(xpu xpu_v1 cpu_v2); gpu=(); threads=4 ;;
    gpu) solvers=(xpu xpu_v1 gpu_v2); gpu=(--gpus-per-node=4); threads=1 ;;
    *) exit 2 ;;
esac
if [[ ${2:-} == --validate ]]; then
    gpu_step=()
    if [[ $backend == gpu ]]; then
        export MPICH_GPU_SUPPORT_ENABLED=1 IGG_CUDAAWARE_MPI=1
        gpu_step=(--gpus-per-task=1 --gpu-bind=single:1)
    fi
    for solver in "${solvers[@]}"; do
        for mode in --no-hide-communication --hide-communication; do
            srun --kill-on-bad-exit=1 --uenv=julia/26.3:v1 --view=juliaup -N2 -n4 --ntasks-per-node=2 \
                -c"$threads" --cpu-bind=cores "${gpu_step[@]}" \
                julia --project=. -t "$threads" tests/runtests.jl --solver "$solver" \
                "--$backend" --mpi "$mode" --steps 5
        done
    done
    exit
fi
dry=${2:-}
[[ -z $dry || $dry == --dry-run ]] || exit 2
alloc=(--parsable --exclusive --partition=normal '--constraint=gh&gpu' --mem=0
       --uenv-passthrough=ignore --account="${SLURM_ACCOUNT:-pde-on-gpu-2026}")
protocol=(--backend "$backend" --steps 200 --warmup-steps 20 --warmup-runs 2 --repeats 7)
if [[ -z $dry ]]; then
    check=$(sbatch "${alloc[@]}" "${gpu[@]}" -N2 -n4 --ntasks-per-node=2 -c"$threads" \
        -t 02:00:00 -J "check-$backend" "$0" "$backend" --validate)
    echo "Numerical validation: $check"
    alloc+=(--dependency="afterok:${check%%;*}" --kill-on-invalid-dep=yes)
fi
submit() {
    local name=$1 nodes=$2 cap=$3 fixed=$4
    shift 4
    if [[ $dry == --dry-run ]]; then
        echo "$name (allocation=$nodes nodes, cap=$cap ranks/node, fixed=${fixed:-auto})"
        "${BENCHMARK_PYTHON:-python3}" "$dir/benchmark_data.py" plan "${protocol[@]}" "$@" --dry-run
    else
        local id
        id=$(SWE_NUMA=1 SWE_RANKS_PER_NODE=$cap SWE_FIXED_NODES=$fixed \
            sbatch "${alloc[@]}" "${gpu[@]}" -N"$nodes" -n"$nodes" --ntasks-per-node=1 -c288 \
            -t 12:00:00 -J "$name" "$dir/suite.slurm" "${protocol[@]}" "$@")
        echo "$name  $id"
    fi
}
if [[ $backend == cpu ]]; then
    submit cpu-local 1 1 '' --solvers serial "${solvers[@]}" --experiments size strong_threads weak_threads \
        --nx 128 256 512 1024 2048 4096 --strong-nx 4096 --weak-nx 512 \
        --threads 1 2 4 8 16 32 64 72 --hide-communication off
    # Four threads per rank, up to 64 ranks/node for continuity with 5497569.
    # Split by grid and solver to keep each allocation within wall time.
    for solver in "${solvers[@]}"; do
        for n in 4096 8192; do
            submit "cpu-$solver-$n" 4 64 '' --solvers "$solver" --experiments strong_mpi \
                --strong-nx "$n" --ranks 1 2 4 8 16 32 64 128 256 --threads-per-rank 4 --hide-communication both
        done
        submit "cpu-weak-$solver" 4 64 '' --solvers "$solver" --experiments weak_mpi \
            --weak-nx 256 512 1024 --ranks 1 2 4 8 16 32 64 128 256 --threads-per-rank 4 --hide-communication both
    done
    # Same 288 cores/node, different rank/thread ratios and NUMA footprints.
    for t in 4 18 72; do
        r=$((288 / t))
        submit "hybrid-$t" 1 "$r" 1 --solvers "${solvers[@]}" --experiments strong_mpi \
            --strong-nx 4032 8064 --ranks "$r" --threads-per-rank "$t" --hide-communication both
    done
else
    submit gpu-size 1 4 '' --solvers "${solvers[@]}" --experiments size --nx 128 256 512 1024 2048 4096 8192 --hide-communication off
    for solver in "${solvers[@]}"; do
        submit "gpu-$solver" 4 4 '' --solvers "$solver" --experiments strong_mpi weak_mpi \
            --strong-nx 2048 4096 8192 --weak-nx 512 2048 4096 --ranks 1 2 4 8 16 --hide-communication both
    done
fi
# Hold global work and total ranks constant; vary only the node distribution.
for nodes in 1 2 4; do
    submit "$backend-placement-$nodes" "$nodes" 4 "$nodes" --solvers "${solvers[@]}" \
        --experiments strong_mpi --strong-nx 4096 8192 --ranks 4 --threads-per-rank "$threads" --hide-communication both
done
