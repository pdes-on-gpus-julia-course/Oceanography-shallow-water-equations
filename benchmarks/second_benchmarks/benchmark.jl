# One configuration/backend per Julia process. Launched by suite.slurm.
using Printf
using LinearAlgebra
using Sockets: gethostname
BLAS.set_num_threads(1)

length(ARGS) == 6 || error("Usage: benchmark.jl solver experiment nx ny ranks output.csv")
const SOLVER_VERSION = get(Dict("xpu" => "base", "xpu_v1" => "v1", "xpu_v2" => "v2",
                               "cpu" => "cpu_v2", "gpu" => "gpu_v2"), lowercase(ARGS[1]), lowercase(ARGS[1]))
const EXPERIMENT = ARGS[2]
SOLVER_VERSION in ("serial", "base", "v1", "v2", "cpu_v2", "gpu_v2") || error("Unknown solver: $SOLVER_VERSION")
const BACKEND = get(ENV, "BENCHMARK_BACKEND", SOLVER_VERSION == "gpu_v2" ? "gpu" : "cpu")
BACKEND in ("cpu", "gpu") || error("BENCHMARK_BACKEND must be cpu or gpu")
SOLVER_VERSION in ("serial", "cpu_v2") && BACKEND != "cpu" && error("$SOLVER_VERSION requires CPU")
SOLVER_VERSION == "gpu_v2" && BACKEND != "gpu" && error("GPU_v2 requires CUDA")
ENV["USE_GPU"] = string(BACKEND == "gpu") # Before loading ParallelStencil.
const ROOT = normpath(joinpath(@__DIR__, "..", ".."))
using MPI
if BACKEND == "gpu"
    include(joinpath(ROOT, "scripts", "gpu_device.jl"))
    GPUDeviceSelection.select_device!(parse(Bool, get(ENV, "USE_MPI", "true")))
end
const FILE = Dict("serial" => "ShallowWater2D.jl", "base" => "ShallowWater2D_xPU_MPI.jl",
                  "v1" => "ShallowWater2D_xPU_MPI_v1.jl",
                  "v2" => "ShallowWater2D_xPU_MPI_v2.jl",
                  "cpu_v2" => "ShallowWater2D_CPU_v2.jl",
                  "gpu_v2" => "ShallowWater2D_GPU_v2.jl")[SOLVER_VERSION]
include(joinpath(ROOT, "src", FILE))
include(joinpath(ROOT, "scripts", "parameters.jl"))
include(joinpath(ROOT, "scripts", "initial_conditions.jl"))
const Solver = getfield(Main, SOLVER_VERSION == "serial" ? :ShallowWater2D :
    SOLVER_VERSION == "cpu_v2" ? :ShallowWater2D_CPU_MPI :
    SOLVER_VERSION == "gpu_v2" ? :ShallowWater2D_GPU_MPI : :ShallowWater2D_xPU_MPI)

# Only the profiling path uses a different wrapper; ordinary timings stay unchanged.
@static if BACKEND == "gpu"
    function profiled_advance!(advance!, sync, barrier, steps, t)
        result = (t, 0.0)
        Solver.CUDA.@profile external=true begin
            # Each rank must enable capture before any rank starts the measured work.
            barrier()
            start = time_ns()
            t = advance!(steps, t)
            sync() # Include completion on every CUDA stream before ending capture.
            result = (t, (time_ns() - start) / 1e9)
        end
        return result
    end
end

function benchmark()
    nx, ny, ranks = parse.(Int, ARGS[3:5])
    output = ARGS[6]
    steps = parse(Int, get(ENV, "STEPS", "200"))
    warmup_steps = parse(Int, get(ENV, "WARMUP_STEPS", "20"))
    warmup_runs = parse(Int, get(ENV, "WARMUP_RUNS", "2"))
    repeats = parse(Int, get(ENV, "REPEATS", "9"))
    steps > 0 && warmup_steps >= 0 && warmup_runs >= 0 && repeats >= 4 ||
        error("Need positive steps, nonnegative warm-ups and at least four repetitions")
    tracing = get(ENV, "SWE_TRACE_GPU", "0") == "1"
    profile_sample = parse(Int, get(ENV, "SWE_PROFILE_SAMPLE", "1"))
    if tracing
        BACKEND == "gpu" || error("SWE_TRACE_GPU requires a CUDA backend")
        warmup_steps > 0 && warmup_runs > 0 || error("Profiling requires step and whole-run warm-ups")
        1 <= profile_sample <= repeats || error("SWE_PROFILE_SAMPLE must be between 1 and REPEATS")
    end
    serial = SOLVER_VERSION == "serial"
    serial && (ranks != 1 || Threads.nthreads() != 1) && error("Serial requires 1 rank/thread")
    use_mpi = !serial && parse(Bool, get(ENV, "USE_MPI", "true"))
    hide_communication = !serial && parse(Bool, get(ENV, "HIDE_COMMUNICATION", "false"))
    boundary_width = (parse(Int, get(ENV, "BW_X", SOLVER_VERSION == "base" ? "8" : "2")),
                      parse(Int, get(ENV, "BW_Y", "2")))
    case = get(ENV, "BENCHMARK_CASE", "circular_dam_break")
    initializers = Dict("circular_dam_break" => initialize_circular_dam_break!,
                        "planar_dam_break" => initialize_planar_dam_break!,
                        "lake_rest" => initialize_lake_at_rest!)
    haskey(initializers, case) || error("Unknown physical case: $case")
    initial! = initializers[case]
    base_nx = parse(Int, get(ENV, "BASE_NX", string(nx)))
    base_ny = parse(Int, get(ENV, "BASE_NY", string(ny)))
    # Same circular dam break and bed as scripts/dam_break.jl for all solvers.
    # Fixed step count: do not stop at a prescribed physical time.
    p = merge(default_parameters(; ttot=Inf), (; nx, ny,
        cfl=parse(Float64, get(ENV, "BENCHMARK_CFL", "0.5")),
        lx=parse(Float64, get(ENV, "BENCHMARK_LX", "20.0")),
        ly=parse(Float64, get(ENV, "BENCHMARK_LY", "20.0"))))
    state, grid = serial ? Solver.initialize_state(p) :
        Solver.initialize_state(p; use_mpi, hide_communication, boundary_width)
    try
        !serial && grid.nprocs != ranks && error("MPI size differs from requested ranks")
        root = serial || grid.me == 0
        root && println("Julia $VERSION; CPU $(Sys.CPU_NAME); solver=$SOLVER_VERSION backend=$BACKEND")
        rank = serial ? 0 : grid.me
        affinity = isfile("/proc/self/status") ? join(filter(line -> startswith(line, "Cpus_allowed_list:"),
                               readlines("/proc/self/status")), " ") : "affinity unavailable"
        println("placement: experiment=$EXPERIMENT solver=$SOLVER_VERSION rank=$rank " *
                "node=$(gethostname()) threads=$(Threads.nthreads()) $affinity")
        root && use_mpi && println("MPI library: ", MPI.Get_library_version())
        root && println("case=$case mpi=$use_mpi hiding=$hide_communication boundary_width=$boundary_width")
        if BACKEND == "gpu"
            device = Solver.CUDA.device()
            println("CUDA identity: rank=$rank node=$(gethostname()) device=$device uuid=$(Solver.CUDA.uuid(device)) " *
                    "CUDA_VISIBLE_DEVICES=$(get(ENV, "CUDA_VISIBLE_DEVICES", "unset"))")
            if root
                Solver.CUDA.versioninfo()
                tracing && println("PROFILED RUN: capture measured sample $profile_sample after warm-up; exclude all samples from speedup analysis")
            end
        end
        sync() = serial ? nothing : Solver.synchronize_backend()
        barrier() = use_mpi ? MPI.Barrier(grid.comm) : nothing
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
            initial!(state, grid, p)
            !serial && Solver.initialize_halos!(state, grid)
            initial_volume = vol()
            t = advance!(warmup_steps, 0.0)
            sync()
            GC.gc() # Outside the timer; GC remains enabled during measurement.
            barrier()
            if tracing && run == warmup_runs + profile_sample
                root && println("Capture: sample=$profile_sample steps=$steps")
                t, elapsed = profiled_advance!(advance!, sync, barrier, steps, t)
            else
                start = time_ns()
                t = advance!(steps, t)
                sync()
                elapsed = (time_ns() - start) / 1e9
            end
            use_mpi && (elapsed = MPI.Allreduce(elapsed, MPI.MAX, grid.comm))
            hmin = depth()
            volume_error = abs(vol() / initial_volume - 1)
            isfinite(hmin) && hmin > 0 && isfinite(volume_error) && volume_error < 1e-10 ||
                error("Invalid depth or volume drift: hmin=$hmin, drift=$volume_error")
            # Discard whole-run warm-ups, including the first calls to diagnostics.
            sample = run - warmup_runs
            if root && sample > 0
                header = "experiment,solver,ranks,threads,nx,ny,steps,warmup_steps,warmup_runs,repeats,sample,runtime_s,physical_time,hmin,volume_error,use_mpi,hide_communication,bw_x,bw_y,case,base_nx,base_ny,cfl,lx,ly,backend,gpus"
                mkpath(dirname(output))
                if isfile(output)
                    first(readlines(output)) == header || error("Unexpected CSV header")
                end
                new_file = !isfile(output)
                open(output, "a") do io
                    new_file && println(io, header)
                    println(io, join((EXPERIMENT, SOLVER_VERSION, ranks, Threads.nthreads(), nx, ny,
                        steps, warmup_steps, warmup_runs, repeats, sample, elapsed, t, hmin,
                        volume_error, use_mpi, hide_communication,
                        serial ? 0 : boundary_width[1], serial ? 0 : boundary_width[2],
                        case, base_nx, base_ny, p.cfl, p.lx, p.ly,
                        BACKEND, BACKEND == "gpu" ? ranks : 0), ','))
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
