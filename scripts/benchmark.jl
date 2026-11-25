using Printf
include(joinpath(@__DIR__, "..", "src", "ShallowWater2D_xPU_MPI.jl"))
include(joinpath(@__DIR__, "initial_conditions.jl"))
include(joinpath(@__DIR__, "parameters.jl"))
using .ShallowWater2D_xPU_MPI
using MPI

function benchmark()
    use_mpi = parse(Bool, get(ENV, "USE_MPI", "false"))
    hide_communication = parse(Bool, get(ENV, "HIDE_COMMUNICATION", "false"))
    nx = parse(Int, get(ENV, "NX", "512"))
    ny = parse(Int, get(ENV, "NY", string(nx)))
    nt = parse(Int, get(ENV, "NT", "100"))
    nt > 10 || error("NT must exceed the ten warm-up iterations")
    bw = (parse(Int, get(ENV, "BW_X", "8")), parse(Int, get(ENV, "BW_Y", "2")))
    p = merge(default_parameters(; ttot=Inf), (; nx, ny))
    state, grid = initialize_state(p; use_mpi, hide_communication, boundary_width=bw)
    try
        initialize_circular_dam_break!(state, grid, p)
        initialize_halos!(state, grid)
        v0 = volume(state, grid)
        synchronize_backend()
        use_mpi && MPI.Barrier(grid.comm)
        t_total_start = time_ns()
        t_start = t_total_start
        t = 0.0
        for it in 1:nt
            if it == 11
                synchronize_backend()
                use_mpi && MPI.Barrier(grid.comm)
                t_start = time_ns()
            end
            Δt = compute_timestep(state, p, grid, t)
            step!(state, p, grid, Δt)
            t += Δt
        end
        synchronize_backend()
        elapsed = (time_ns() - t_start) / 1e9
        total = (time_ns() - t_total_start) / 1e9
        if use_mpi
            elapsed = MPI.Allreduce(elapsed, MPI.MAX, grid.comm)
            total = MPI.Allreduce(total, MPI.MAX, grid.comm)
        end
        t_it = elapsed / (nt - 10)
        # Lecture lower-bound metric: read + write each persistent evolving field
        # h, ζ, Vx, Vy, qx, qy, and read the static bed B. Work arrays are excluded.
        # Use exact global staggered sizes, excluding MPI halos/duplicate faces.
        ncell = nx * ny
        nface = (nx + 1) * ny + nx * (ny + 1)
        effective_accesses = 2 * (2ncell + 2nface) + ncell
        A_eff = effective_accesses * sizeof(Float64) / 1e9
        T_eff = A_eff / t_it
        volume_error = volume(state, grid) / v0 - 1
        hmin = minimum_depth(state, grid)
        isfinite(hmin) && hmin > 0 && abs(volume_error) < 1e-10 ||
            error("Benchmark failed stability/conservation checks")
        if grid.me == 0
            backend = ShallowWater2D_xPU_MPI.USE_GPU ? "CUDA" : "Threads"
            overlap = hide_communication && ShallowWater2D_xPU_MPI.USE_GPU && grid.nprocs > 1
            @printf("backend=%s ranks=%d threads/rank=%d overlap=%s global=%dx%d\n",
                    backend, grid.nprocs, Threads.nthreads(), overlap, nx, ny)
            @printf("total=%.6e s timed=%.6e s t_it=%.6e s accesses=%d A_eff=%.6e GB T_eff=%.6f GB/s\n",
                    total, elapsed, t_it, effective_accesses, A_eff, T_eff)
            @printf("physical_time=%.6e min(h)=%.6e relative_volume_error=%.3e\n", t, hmin, volume_error)
            output = get(ENV, "BENCHMARK_CSV", "")
            if !isempty(output)
                mkpath(dirname(output))
                write_header = !isfile(output)
                open(output, "a") do io
                    write_header && println(io, "backend,ranks,threads,hidden,nx,ny,nt,total_s,timed_s,t_it_s,effective_accesses,A_eff_GB,T_eff_GBs,physical_time,volume_error")
                    println(io, join((backend, grid.nprocs, Threads.nthreads(), overlap,
                        nx, ny, nt, total, elapsed, t_it, effective_accesses, A_eff, T_eff, t, volume_error), ','))
                end
            end
        end
    finally
        finalize_grid(grid)
    end
end

benchmark()
