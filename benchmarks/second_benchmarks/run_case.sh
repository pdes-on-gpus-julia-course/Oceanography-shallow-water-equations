# Shared launch settings for complete and incremental CPU campaigns.
# Source from the repository root after defining uenv, view and out.
run_case() {
    local solver="$1" experiment="$2" nx="$3" ny="$4" ranks="$5" threads="$6"
    srun --uenv="$uenv" --view="$view" --exact \
        --nodes="1-${SLURM_JOB_NUM_NODES}" --distribution=block:block \
        --ntasks="$ranks" --cpus-per-task="$threads" --cpu-bind=cores \
        julia --project=. --startup-file=no -t "$threads" \
        benchmarks/second_benchmarks/benchmark.jl \
        "$solver" "$experiment" "$nx" "$ny" "$ranks" "$out/samples.csv"
}
