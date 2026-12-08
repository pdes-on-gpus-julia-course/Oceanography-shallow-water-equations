include("benchmark.jl")
using CUDA

# Same physical views and reductions as the two production compute_timestep methods.
@views function profile_local_maxima(state, grid)
    jr = grid.jlo:grid.jhi
    if SOLVER_VERSION == "base"
        return [maximum(state.h[:, jr]), maximum(abs, state.Vx[:, jr]),
                maximum(abs, state.Vy[:, grid.jlo:grid.jhi+1])]
    end
    ir = grid.ilo:grid.ihi
    return [maximum(state.h[ir, jr]), maximum(abs, state.Vx[grid.ilo:grid.ihi+1, jr]),
            maximum(abs, state.Vy[ir, grid.jlo:grid.jhi+1])]
end

function measure_cfl(state, p, grid, t)
    # First window measures production calls. Second window replays the CFL
    # on the same per-step state to time its parts and check the resulting dt.
    n = 20
    times = zeros(4, n)
    for split in (false, true)
        CUDA.synchronize()
        MPI.Barrier(grid.comm)
        for i in 0:n  # Discard the first iteration of each window.
            if split
                local_start = time_ns()
                maxima = profile_local_maxima(state, grid)
                local_end = time_ns()  # All three maxima are host scalars.
                maxima = MPI.Allreduce(maxima, MPI.MAX, grid.comm)
                collective_end = time_ns()
                c = sqrt(p.g * maxima[1])
                replay_dt = min(p.cfl / ((maxima[2]+c)/grid.dx + (maxima[3]+c)/grid.dy), p.ttot-t)
                dt = Solver.compute_timestep(state, p, grid, t)
                @assert replay_dt == dt
                if i > 0
                    times[3,i] = local_end - local_start
                    times[4,i] = collective_end - local_end
                end
            else
                start = time_ns()
                dt = Solver.compute_timestep(state, p, grid, t)
                CUDA.synchronize()
                mid = time_ns()
            end
            Solver.step!(state, p, grid, dt)
            CUDA.synchronize()
            stop = time_ns()
            if !split && i > 0
                times[1,i] = mid - start
                times[2,i] = stop - mid
            end
            t += dt
        end
    end
    # Per-iteration slowest rank, reduced after both measurement windows.
    peak = MPI.Allreduce(times, MPI.MAX, grid.comm)
    if grid.me == 0
        ms = vec(sum(peak; dims=2)) ./ (n * 1e6)
        @printf("CFL_PROFILE solver=%s ranks=%d root_h=%dx%d CFL_ms=%.3f step_ms=%.3f local_maxima_ms=%.3f allreduce_ms=%.3f\n",
                SOLVER_VERSION, grid.nprocs, size(state.h,1), size(state.h,2), ms[1], ms[2], ms[3], ms[4])
    end
end

benchmark(; after_samples=measure_cfl)
