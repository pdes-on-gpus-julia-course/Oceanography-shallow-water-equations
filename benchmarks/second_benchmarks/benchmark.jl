# One configuration per Julia process. Launched by suite.slurm, on CPU only.
using Printf
using LinearAlgebra
using Sockets: gethostname
BLAS.set_num_threads(1)
Sys.ARCH == :aarch64 || error("This suite targets the ARM Grace CPUs on Daint GH200 nodes")

length(ARGS) == 6 || error("Usage: benchmark.jl solver experiment nx ny ranks output.csv")
const SOLVER_VERSION = ARGS[1]
const EXPERIMENT = ARGS[2]
SOLVER_VERSION in ("serial", "base", "v1", "v2") || error("Unknown solver: $SOLVER_VERSION")
ENV["USE_GPU"] = "false" # Must be set before loading ParallelStencil.
const ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const FILE = Dict("serial" => "ShallowWater2D.jl", "base" => "ShallowWater2D_xPU_MPI.jl",
                  "v1" => "ShallowWater2D_xPU_MPI_v1.jl",
                  "v2" => "ShallowWater2D_xPU_MPI_v2.jl")[SOLVER_VERSION]
include(joinpath(ROOT, "src", FILE))
include(joinpath(ROOT, "scripts", "parameters.jl"))
include(joinpath(ROOT, "scripts", "initial_conditions.jl"))
const Solver = SOLVER_VERSION == "serial" ? ShallowWater2D : ShallowWater2D_xPU_MPI
using MPI

function benchmark()
    nx, ny, ranks = parse.(Int, ARGS[3:5])
    output = ARGS[6]
    steps = parse(Int, get(ENV, "STEPS", "100"))
    warmup_steps = parse(Int, get(ENV, "WARMUP_STEPS", "10"))
    warmup_runs = parse(Int, get(ENV, "WARMUP_RUNS", "2"))
    repeats = parse(Int, get(ENV, "REPEATS", "7"))
    steps > 0 && warmup_steps > 0 && warmup_runs > 0 && repeats >= 4 ||
        error("Need positive steps/warm-ups and at least four repetitions")
    serial = SOLVER_VERSION == "serial"
    serial && (ranks != 1 || Threads.nthreads() != 1) && error("Serial requires 1 rank/thread")
    # Same circular dam break and bed as scripts/dam_break.jl for all solvers.
    # Fixed step count: do not stop at a prescribed physical time.
    p = merge(default_parameters(; ttot=Inf), (; nx, ny))
    state, grid = serial ? Solver.initialize_state(p) :
        Solver.initialize_state(p; use_mpi=true, hide_communication=false)
    try
        !serial && grid.nprocs != ranks && error("MPI size differs from requested ranks")
        root = serial || grid.me == 0
        root && println("Julia $VERSION; CPU $(Sys.CPU_NAME); solver=$SOLVER_VERSION")
        rank = serial ? 0 : grid.me
        affinity = join(filter(line -> startswith(line, "Cpus_allowed_list:"),
                               readlines("/proc/self/status")), " ")
        println("placement: experiment=$EXPERIMENT solver=$SOLVER_VERSION rank=$rank " *
                "node=$(gethostname()) threads=$(Threads.nthreads()) $affinity")
        root && !serial && println("MPI library: ", MPI.Get_library_version())
        sync() = serial ? nothing : Solver.synchronize_backend()
        barrier() = serial ? nothing : MPI.Barrier(grid.comm)
        vol() = serial ? sum(state.h) * grid.dx * grid.dy : Solver.volume(state, grid)
        depth() = serial ? minimum(state.h) : Solver.minimum_depth(state, grid)
        function advance!(n, t)
            for _ in 1:n
                dt = Solver.compute_timestep(state, p, grid, t)
                Solver.step!(state, p, grid, dt)
                t += dt
            end
            return t
        end

        for run in 1:(warmup_runs + repeats)
            # Reuse buffers, but restart the identical physical problem each time.
            foreach(A -> fill!(A, 0), state)
            initialize_circular_dam_break!(state, grid, p)
            !serial && Solver.initialize_halos!(state, grid)
            initial_volume = vol()
            t = advance!(warmup_steps, 0.0)
            sync()
            GC.gc() # Outside the timer; GC remains enabled during measurement.
            barrier()
            start = time_ns()
            t = advance!(steps, t)
            sync()
            elapsed = (time_ns() - start) / 1e9
            !serial && (elapsed = MPI.Allreduce(elapsed, MPI.MAX, grid.comm))
            hmin = depth()
            volume_error = abs(vol() / initial_volume - 1)
            isfinite(hmin) && hmin > 0 && isfinite(volume_error) && volume_error < 1e-10 ||
                error("Invalid depth or volume drift: hmin=$hmin, drift=$volume_error")
            # Discard whole-run warm-ups, including the first calls to diagnostics.
            sample = run - warmup_runs
            if root && sample > 0
                header = "experiment,solver,ranks,threads,nx,ny,steps,warmup_steps,warmup_runs,repeats,sample,runtime_s,physical_time,hmin,volume_error"
                mkpath(dirname(output))
                if isfile(output)
                    first(readlines(output)) == header || error("Unexpected CSV header")
                end
                new_file = !isfile(output)
                open(output, "a") do io
                    new_file && println(io, header)
                    println(io, join((EXPERIMENT, SOLVER_VERSION, ranks, Threads.nthreads(), nx, ny,
                        steps, warmup_steps, warmup_runs, repeats, sample, elapsed, t, hmin,
                        volume_error), ','))
                end
                @printf("%s %s %dx%d ranks=%d threads=%d sample=%d runtime=%.6g s\n",
                    EXPERIMENT, SOLVER_VERSION, nx, ny, ranks, Threads.nthreads(), sample, elapsed)
            end
        end
    finally
        !serial && Solver.finalize_grid(grid)
    end
end

benchmark()
