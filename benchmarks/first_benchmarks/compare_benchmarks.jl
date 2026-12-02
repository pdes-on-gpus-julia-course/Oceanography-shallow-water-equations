# Compare solver versions with identical resources, or scaling configurations
# against a measured one-worker baseline. Dimensions and step counts must match.
using Printf
length(ARGS) >= 2 || error("Usage: julia benchmarks/compare_benchmarks.jl baseline.csv result.csv [result.csv ...]")
function read_rows(path)
    lines = readlines(path)
    header = Symbol.(split(first(lines), ','))
    return [Dict(zip(header, split(line, ','))) for line in lines[2:end] if !isempty(line)]
end
baseline = only(read_rows(ARGS[1]))
t1 = parse(Float64, baseline[:t_it_s])
for path in ARGS[2:end], row in read_rows(path)
    all(row[k] == baseline[k] for k in (:nx, :ny, :nt)) || error("Strong scaling requires matching nx, ny and nt")
    t_it = parse(Float64, row[:t_it_s])
    speedup = t1 / t_it
    if get(row, :solver, "base") != get(baseline, :solver, "base")
        all(row[k] == baseline[k] for k in (:backend, :ranks, :threads, :hidden)) ||
            error("Solver comparisons require matching backend, ranks, threads and overlap")
        @printf("%s: solver %s to %s speedup=%.4f\n", path,
                get(baseline, :solver, "base"), get(row, :solver, "base"), speedup)
        continue
    end
    parse(Int, baseline[:ranks]) == 1 || error("Scaling baseline must have one rank")
    parse(Int, baseline[:threads]) == 1 || error("Scaling baseline must have one thread or one GPU")
    if row[:backend] != baseline[:backend]
        @printf("%s: %s to %s accelerator speedup=%.4f\n",
                path, baseline[:backend], row[:backend], speedup)
        continue
    end
    workers = parse(Int, row[:ranks]) * (row[:backend] == "CUDA" ? 1 : parse(Int, row[:threads]))
    @printf("%s: %s ranks=%s threads=%s hidden=%s speedup=%.4f efficiency=%.4f\n",
            path, row[:backend], row[:ranks], row[:threads], row[:hidden], speedup, speedup/workers)
end
