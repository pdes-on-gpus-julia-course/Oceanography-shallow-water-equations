#!/usr/bin/env bash
# Runs inside the worker's uenv and NUMA binding, outside the profiler/timer.
set -euo pipefail
diagnostic_dir=${1:?usage: gpu_diagnostics.sh DIRECTORY COMMAND [ARGS...]}
shift
mkdir -p "$diagnostic_dir"
prefix="$diagnostic_dir/rank-${SLURM_PROCID:-0}"
worker_pid=""
sampler_pid=""
cleanup() {
    if [[ -n $sampler_pid ]]; then
        kill "$sampler_pid" 2>/dev/null || true
        wait "$sampler_pid" 2>/dev/null || true
    fi
    if [[ -n $worker_pid ]]; then
        kill "$worker_pid" 2>/dev/null || true
        wait "$worker_pid" 2>/dev/null || true
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

command -v nvidia-smi >/dev/null || { echo "nvidia-smi is missing from the worker environment" >&2; exit 127; }
if [[ ${SWE_TRACE_GPU:-0} == 1 ]]; then
    command -v "${SWE_NSYS:-nsys}" >/dev/null || {
        echo "Nsight Systems is missing from the worker uenv; set SWE_NSYS to its executable path" >&2
        exit 127
    }
fi
{
    date -u
    hostname
    printf 'rank=%s local_rank=%s CUDA_VISIBLE_DEVICES=%s\n' \
        "${SLURM_PROCID:-0}" "${SLURM_LOCALID:-0}" "${CUDA_VISIBLE_DEVICES:-unset}"
    printf 'trace=%s profile_sample=%s\n' "${SWE_TRACE_GPU:-0}" "${SWE_PROFILE_SAMPLE:-1}"
    if [[ ${SWE_TRACE_GPU:-0} == 1 ]]; then
        command -v "${SWE_NSYS:-nsys}"
        "${SWE_NSYS:-nsys}" --version
    fi
    command -v nvidia-smi
    nvidia-smi -L
    nvidia-smi -q
} > "$prefix-info.txt" 2>&1

# Query all node GPUs: CUDA_VISIBLE_DEVICES does not reliably filter nvidia-smi.
# Match the UUID printed by Julia to these records. N/A fields are kept as such.
query=timestamp,index,uuid,pstate,clocks.current.sm,clocks.current.memory,power.draw,power.limit,temperature.gpu,utilization.gpu,memory.used
nvidia-smi --query-gpu="$query" --format=csv > "$prefix-telemetry.csv" 2> "$prefix-telemetry.err"
nvidia-smi --query-gpu="$query" --format=csv,noheader --loop=1 \
    >> "$prefix-telemetry.csv" 2>> "$prefix-telemetry.err" &
sampler_pid=$!
"$@" &
worker_pid=$!
status=0
wait "$worker_pid" || status=$?
worker_pid=""
if ! kill -0 "$sampler_pid" 2>/dev/null; then
    echo "GPU telemetry sampler stopped unexpectedly; see $prefix-telemetry.err" >&2
    status=1
fi
exit "$status"
