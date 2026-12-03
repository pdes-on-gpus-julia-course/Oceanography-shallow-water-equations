#!/usr/bin/env bash
# Invoke inside the worker uenv. Keep Nsight's own environment separate from
# the Julia target's OpenSSL preload, preserving Nsight's injected libraries.
set -euo pipefail
if [[ ${1:-} == --target ]]; then
    shift
    : "${SWE_PROFILE_LIBCRYPTO:?Missing OpenSSL path from the unprofiled preflight}"
    [[ -r $SWE_PROFILE_LIBCRYPTO ]] || { echo "Unreadable libcrypto: $SWE_PROFILE_LIBCRYPTO" >&2; exit 1; }
    # Read LD_PRELOAD here, AFTER Nsight has added its injection libraries.
    export LD_PRELOAD="$SWE_PROFILE_LIBCRYPTO${LD_PRELOAD:+:$LD_PRELOAD}"
    printf 'target LD_PRELOAD=%s\n' "$LD_PRELOAD" >> "${SWE_PROFILE_LIBRARY_LOG:?}"
    exec "$@"
fi

prefix="${1:?usage: profile_gpu.sh TRACE_PREFIX COMMAND [ARGS...]}-${SLURM_PROCID:-0}"
shift
export SWE_PROFILE_LIBRARY_LOG="$prefix-libraries.txt"
if [[ -z ${SWE_PROFILE_LIBCRYPTO:-} ]]; then
    # Reproduce the successful ordinary Julia/MPI loader environment before
    # Nsight can preload an older system libcrypto through its injection code.
    SWE_PROFILE_LIBCRYPTO=$(julia --project=. --startup-file=no -t 1 -e '
        using Libdl, MPI
        paths = unique(realpath(p) for p in Libdl.dllist()
            if occursin(r"^libcrypto[.]so([.]|$)", basename(p)))
        length(paths) == 1 || error("Expected one loaded libcrypto, found: $paths. Set SWE_PROFILE_LIBCRYPTO explicitly.")
        print(only(paths))
    ')
fi
[[ -n $SWE_PROFILE_LIBCRYPTO && -r $SWE_PROFILE_LIBCRYPTO ]] || {
    echo "Cannot discover a readable libcrypto from unprofiled Julia/MPI" >&2; exit 1;
}
export SWE_PROFILE_LIBCRYPTO
{
    date -u
    printf 'unprofiled Julia/MPI libcrypto=%s\n' "$SWE_PROFILE_LIBCRYPTO"
    sha256sum "$SWE_PROFILE_LIBCRYPTO"
} > "$SWE_PROFILE_LIBRARY_LOG"
echo "Nsight target OpenSSL: rank=${SLURM_PROCID:-0} libcrypto=$SWE_PROFILE_LIBCRYPTO"

exec "${SWE_NSYS:-nsys}" profile --sample=none --cpuctxsw=none \
    --trace=cuda,mpi --mpi-impl=mpich --cuda-event-trace=false \
    --capture-range=cudaProfilerApi --capture-range-end=stop --kill=none \
    -o "$prefix" bash "${BASH_SOURCE[0]}" --target "$@"
