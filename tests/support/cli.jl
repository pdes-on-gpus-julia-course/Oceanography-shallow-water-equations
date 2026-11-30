# Shared command-line handling for serial, xPU, CPU_v2 and GPU_v2 runners.
# Parses backend, MPI ranks, communication hiding, regression grid/step limits
# and boundary widths. Flags override legacy environment-variable defaults.

# configure() selects the backend before solver loading and returns the options
# consumed directly by the shared numerical suite. If requested, it launches
# MPI workers with the same Julia project and threads per rank, forwarding flags
# and their exit status. Worker/rank markers prevent recursive MPI launches.
# Included by the runners; use either runner with --help to list its options.
# Help and argument parsing do not require loading the solver or MPI.

module TestCLI

const HELP = """
Usage: julia --project [-t THREADS] tests/runtests.jl [OPTIONS]
       julia --project [-t THREADS] tests/runtests_v1.jl [OPTIONS]
       julia --project [-t THREADS] tests/runtests_cpu_v2.jl [OPTIONS]
       julia --project [-t THREADS] tests/runtests_gpu_v2.jl [OPTIONS]
       julia --project tests/runtests_serial.jl [OPTIONS]

  --solver NAME            serial, xpu/base, xpu_v1/v1, cpu_v2/cpu, gpu_v2/gpu
                           xpu_v2/v2 remains available only when selected
  --cpu                    Use CPU threads
  --gpu                    Use CUDA
  --mpi                    Enable MPI (launch 4 local ranks by default)
  --ranks N                Launch N MPI ranks; implies --mpi
  --no-mpi                 Disable MPI
  --hide-communication     Enable communication hiding; requires MPI
  --no-hide-communication  Disable communication hiding
  --nx N                   Global regression grid columns (default: automatic)
  --ny N                   Global regression grid rows (default: automatic)
  --steps N                Maximum regression steps (default: 50)
  --boundary-width BX BY   Communication boundary widths (default: solver's)
  --stoker-full            Extended Stoker check: nx=255, t=8, original L1 limits
  --verbose                Print Stoker diagnostics every 10 steps
  -h, --help               Show this help

Julia's -t option sets threads per rank. Existing USE_GPU, USE_MPI and
HIDE_COMMUNICATION environment settings remain defaults for omitted flags.
Under an external MPI launcher the runner uses the existing ranks.
GPU_v2 defaults to CUDA and rejects hiding; --cpu checks its kernels only.
CPU_v2 and serial reject --gpu. Serial also rejects MPI and hiding.
Real GPU runs select one visible GPU per local MPI rank before allocation.
Grid/step options affect regression cases. Stoker defaults to nx=128, t=2;
--stoker-full selects nx=255, t=8. Each preset has its own error tolerances.
"""

function positive_integer(value, flag; minimum=1)
    parsed = tryparse(Int, value)
    !isnothing(parsed) && parsed >= minimum || error("$flag requires an integer >= $minimum")
    return parsed
end

function parse_options(args; env=ENV, default_solver="base")
    solver = default_solver
    gpu = parse(Bool, get(env, "USE_GPU", "false"))
    backend_explicit = false
    mpi = parse(Bool, get(env, "USE_MPI", "false"))
    hide = parse(Bool, get(env, "HIDE_COMMUNICATION", "false"))
    ranks, launch, worker = 4, false, false
    nx = haskey(env, "TEST_NX") ? positive_integer(env["TEST_NX"], "TEST_NX"; minimum=3) : nothing
    ny = haskey(env, "TEST_NY") ? positive_integer(env["TEST_NY"], "TEST_NY"; minimum=3) : nothing
    steps, boundary_width = 50, nothing
    stoker_full, verbose = false, false
    i = 1
    while i <= length(args)
        arg = args[i]
        if arg in ("-h", "--help")
            return (; help=true)
        elseif arg == "--cpu"
            gpu = false
            backend_explicit = true
        elseif arg == "--gpu"
            gpu = true
            backend_explicit = true
        elseif arg == "--solver"
            i < length(args) || error("--solver requires a name")
            i += 1
            name = lowercase(args[i])
            solver = get(Dict("xpu" => "base", "xpu_v1" => "v1", "xpu_v2" => "v2",
                              "cpu" => "cpu_v2", "gpu" => "gpu_v2"), name, name)
        elseif arg == "--mpi"
            mpi, launch = true, true
        elseif arg == "--no-mpi"
            mpi, launch, hide = false, false, false
        elseif arg == "--hide-communication"
            hide = true
        elseif arg == "--no-hide-communication"
            hide = false
        elseif arg == "--stoker-full"
            stoker_full = true
        elseif arg == "--verbose"
            verbose = true
        elseif arg in ("--ranks", "--nx", "--ny", "--steps")
            i < length(args) || error("$arg requires an integer value")
            i += 1
            value = positive_integer(args[i], arg; minimum=arg in ("--nx", "--ny") ? 3 : 1)
            if arg == "--ranks"
                ranks, mpi, launch = value, true, true
            elseif arg == "--nx"
                nx = value
            elseif arg == "--ny"
                ny = value
            else
                steps = value
            end
        elseif arg == "--boundary-width"
            i + 2 <= length(args) || error("--boundary-width requires BX BY")
            boundary_width = (positive_integer(args[i+1], arg), positive_integer(args[i+2], arg))
            i += 2
        elseif arg == "--mpi-worker"
            worker = true  # Internal marker: never recursively launch workers.
        else
            error("Unknown option: $arg. Use --help for available options")
        end
        i += 1
    end
    solver in ("serial", "base", "v1", "v2", "cpu_v2", "gpu_v2") || error("Unknown solver: $solver")
    solver == "gpu_v2" && !backend_explicit && (gpu = true)
    solver in ("serial", "cpu_v2") && gpu && error("$solver supports --cpu only")
    solver == "serial" && (mpi || hide) && error("Serial tests require --no-mpi and no hiding")
    solver == "gpu_v2" && hide && error("GPU_v2 uses synchronous MPI exchanges; disable hiding")
    hide && !mpi && error("--hide-communication requires --mpi (or USE_MPI=true)")
    return (; help=false, solver, gpu, mpi, hide, ranks, launch, worker, nx, ny, steps,
            boundary_width, stoker_full, verbose)
end

function launch_mpi(options, args, script)
    project_file = Base.active_project()
    isnothing(project_file) && error("Run Julia with --project")
    project = dirname(project_file)
    script = abspath(script)
    threads = Threads.nthreads()
    worker_args = [args; "--mpi-worker"]
    command = `$(MPI.mpiexec()) -n $(options.ranks) $(Base.julia_cmd()) --project=$project --threads=$threads $script $worker_args`
    process = run(ignorestatus(command))
    exit(process.exitcode)
end

function configure(args, script; default_solver="base")
    options = parse_options(args; default_solver)
    if options.help
        println(HELP)
        exit(0)
    end
    # The solver selects its backend at load time. All other test options are
    # passed directly to run_validation, without routing them through ENV.
    ENV["USE_GPU"] = string(options.gpu)

    # Standard MPI/Slurm rank markers prevent relaunch under mpiexec or srun.
    external_launcher = any(haskey(ENV, key) for key in
        ("PMI_RANK", "PMIX_RANK", "OMPI_COMM_WORLD_RANK", "MPI_LOCALRANKID", "SLURM_PROCID"))
    if options.launch && !options.worker && !external_launcher
        @eval import MPI
        # MPI is loaded lazily so --help works before installing dependencies.
        Base.invokelatest(launch_mpi, options, args, script)
    end
    return options
end

end # module TestCLI
