# Called by profile_gpu_8192.slurm with the standard benchmark arguments.
include("benchmark.jl")
using CUDA

function profile_phases(state, p, grid, t)
    println("Physical grid: ", (p.nx, p.ny), "   allocated h: ", size(state.h),
            "   strides: ", strides(state.h))
    # Continue the last validated sample. Synchronize at phase boundaries
    # only in this diagnostic, so the reference CSV retains normal overlap.
    cfl_ns = UInt64(0)
    step_ns = UInt64(0)
    n = 20
    CUDA.synchronize()
    for _ in 1:n
        start = time_ns()
        dt = Solver.compute_timestep(state, p, grid, t)
        CUDA.synchronize()
        split = time_ns()
        Solver.step!(state, p, grid, dt)
        CUDA.synchronize()
        stop = time_ns()
        cfl_ns += split - start
        step_ns += stop - split
        t += dt
    end
    @printf("PHASES %s  CFL %.3f ms/step  step! %.3f ms/step\n",
            SOLVER_VERSION, cfl_ns / n / 1e6, step_ns / n / 1e6)

    println("\n=== compute_timestep: one warmed CFL calculation ===")
    CUDA.@profile begin
        Solver.compute_timestep(state, p, grid, t)
        CUDA.synchronize()
    end
    dt = Solver.compute_timestep(state, p, grid, t)
    CUDA.synchronize()
    println("\n=== step!: one warmed update ===")
    CUDA.@profile begin
        Solver.step!(state, p, grid, dt)
        CUDA.synchronize()
    end
end

benchmark(; after_samples=profile_phases)
