# Mesh refinement of the existing solvers against the existing Stoker reference.
# Run on ALPS; plotting is deliberately a separate Python command.
using Printf
using Dates
using SHA

const ROOT = normpath(joinpath(@__DIR__, ".."))
const HELP = """
Stoker mesh convergence (run from the repository root):
  julia --project numerical_validation/stoker_convergence.jl [OPTIONS]

  --solver NAME       serial (default), xpu/base, xpu_v1/v1, cpu_v2, gpu_v2
  --backend cpu|gpu   Default: USE_GPU environment, otherwise cpu
  --nx N ...          Even column counts, default: 128 256 512 1024
  --ny N              Fixed transverse resolution; default: ny=nx
  --time T            Common final physical time, default: 8
  --cfl C             0 < C <= 0.5, default: 0.5
  --mpi / --no-mpi    Default: USE_MPI environment, otherwise false
  --hide-communication / --no-hide-communication
                     Default: HIDE_COMMUNICATION environment, otherwise false
  --output-dir PATH   New directory; existing paths are never overwritten
  -h / --help         Show this help

MPI ranks are supplied by srun, not launched by this script. A Julia process
loads exactly one backend/solver. The serial solver requires one CPU thread.
"""

function parse_options(args)
    solver = "serial"
    backend = get(ENV, "USE_GPU", "false") == "true" ? "gpu" : "cpu"
    nx, ny, time, cfl, output = [128, 256, 512, 1024], nothing, 8.0, 0.5, nothing
    mpi = parse(Bool, get(ENV, "USE_MPI", "false"))
    hide = parse(Bool, get(ENV, "HIDE_COMMUNICATION", "false"))
    i = 1
    while i <= length(args)
        flag = args[i]
        if flag in ("--help", "-h")
            println(HELP)
            exit(0)
        elseif flag == "--nx"
            nx = Int[]
            while i < length(args) && !startswith(args[i+1], "--")
                push!(nx, parse(Int, args[i+1]))
                i += 1
            end
            isempty(nx) && error("--nx needs at least one resolution")
        elseif flag in ("--solver", "--backend", "--ny", "--time", "--cfl", "--output-dir")
            i < length(args) || error("Missing value for $flag")
            i += 1
            value = args[i]
            if flag == "--solver"
                solver = get(Dict("xpu" => "base", "xpu_v1" => "v1"), lowercase(value), lowercase(value))
            elseif flag == "--backend"
                backend = lowercase(value)
            elseif flag == "--ny"
                ny = parse(Int, value)
            elseif flag == "--time"
                time = parse(Float64, value)
            elseif flag == "--cfl"
                cfl = parse(Float64, value)
            else
                output = value
            end
        elseif flag in ("--mpi", "--no-mpi")
            mpi = flag == "--mpi"
        elseif flag in ("--hide-communication", "--no-hide-communication")
            hide = flag == "--hide-communication"
        else
            error("Unknown option: $flag\n$HELP")
        end
        i += 1
    end
    solver in ("serial", "base", "v1", "cpu_v2", "gpu_v2") || error("Unsupported solver: $solver")
    backend in ("cpu", "gpu") || error("Backend must be cpu or gpu")
    all(n -> n >= 4 && iseven(n), nx) || error("Use even nx >= 4 so the initial dam lies on a cell face")
    isnothing(ny) || ny >= 3 || error("--ny must be at least 3")
    isfinite(time) && time > 0 || error("--time must be finite and positive")
    0 < cfl <= 0.5 || error("Use 0 < CFL <= 0.5")
    solver in ("serial", "cpu_v2") && backend != "cpu" && error("$solver requires --backend cpu")
    solver == "gpu_v2" && backend != "gpu" && error("gpu_v2 requires --backend gpu")
    solver == "serial" && (mpi || hide || Threads.nthreads() != 1) &&
        error("Serial requires one CPU thread, --no-mpi and no communication hiding")
    hide && !mpi && error("Hiding requires --mpi and multiple ranks")
    # Avoid several non-MPI workers racing to create/write the same output.
    parse(Int, get(ENV, "SLURM_NTASKS", "1")) > 1 && !mpi &&
        error("A multi-task Slurm allocation requires --mpi")
    return (; solver, backend, nx=sort(unique(nx)), ny, time, cfl, mpi, hide, output)
end

const OPTIONS = parse_options(ARGS)
ENV["USE_GPU"] = string(OPTIONS.backend == "gpu")
include(joinpath(ROOT, "tests", "stoker_validation.jl"))
include(joinpath(ROOT, "scripts", "parameters.jl"))
const SERIAL = OPTIONS.solver == "serial"
const SOLVER_FILE = Dict("serial" => "ShallowWater2D.jl", "base" => "ShallowWater2D_xPU_MPI.jl",
    "v1" => "ShallowWater2D_xPU_MPI_v1.jl", "cpu_v2" => "ShallowWater2D_CPU_v2.jl",
    "gpu_v2" => "ShallowWater2D_GPU_v2.jl")[OPTIONS.solver]
if !SERIAL
    using MPI
end
const OWNS_MPI = OPTIONS.mpi && !MPI.Initialized()
if OWNS_MPI
    MPI.Init()
end
if OPTIONS.backend == "gpu"
    include(joinpath(ROOT, "scripts", "gpu_device.jl"))
    GPUDeviceSelection.select_device!(OPTIONS.mpi)
end
if !SERIAL
    include(joinpath(ROOT, "src", SOLVER_FILE))
end
const Solver = SERIAL ? StokerValidation.ShallowWater2D : getfield(Main,
    OPTIONS.solver == "cpu_v2" ? :ShallowWater2D_CPU_MPI :
    OPTIONS.solver == "gpu_v2" ? :ShallowWater2D_GPU_MPI : :ShallowWater2D_xPU_MPI)
const REFERENCE = StokerValidation.ShallowWater2D

function write_csv(path, rows)
    isempty(rows) && error("Refusing an empty CSV: $path")
    open(path, "w") do io
        println(io, join(string.(keys(first(rows))), ','))
        for row in rows
            println(io, join(string.(values(row)), ','))
        end
    end
end

function write_metadata(out, ranks)
    open(joinpath(out, "metadata.txt"), "w") do io
        println(io, "Created UTC: ", Dates.now(Dates.UTC))
        println(io, "Julia: $VERSION; CPU: $(Sys.CPU_NAME); threads/rank: $(Threads.nthreads()); ranks: $ranks")
        println(io, "Options: ", OPTIONS)
        println(io, "Arguments: ", repr(ARGS))
        for key in ("SLURM_JOB_ID", "SLURM_JOB_NODELIST", "SLURM_CPUS_PER_TASK",
                    "SLURM_NTASKS", "CUDA_VISIBLE_DEVICES", "MPICH_GPU_SUPPORT_ENABLED",
                    "IGG_CUDAAWARE_MPI")
            println(io, key, "=", get(ENV, key, "unset"))
        end
        try
            println(io, "Git SHA: ", readchomp(`git -C $ROOT rev-parse HEAD`))
            println(io, "Git status:\n", readchomp(`git -C $ROOT status --short`))
        catch
            println(io, "Git metadata unavailable")
        end
        paths = unique([joinpath("src", SOLVER_FILE), "src/ShallowWater2D.jl",
            "src/cpu_halo_overlap.jl", "scripts/gpu_device.jl", "scripts/parameters.jl",
            "scripts/initial_conditions.jl", "tests/stoker_validation.jl", "Project.toml",
            "Manifest.toml", "numerical_validation/stoker_convergence.jl", "numerical_validation/plot.py"])
        for path in paths
            isfile(joinpath(ROOT, path)) && println(io, bytes2hex(sha256(read(joinpath(ROOT, path)))), "  ", path)
        end
        if OPTIONS.backend == "gpu"
            Solver.CUDA.versioninfo(io)
        end
        OPTIONS.mpi && println(io, "MPI library: ", MPI.Get_library_version())
    end
end

# Inspect physical fields only: exterior ghosts and shared faces are not volume.
function diagnostics(state, grid, initial_volume)
    ilo = hasproperty(grid, :ilo) ? grid.ilo : 1
    ihi = hasproperty(grid, :ihi) ? grid.ihi : size(state.h, 1)
    jlo = hasproperty(grid, :jlo) ? grid.jlo : 1
    jhi = hasproperty(grid, :jhi) ? grid.jhi : size(state.h, 2)
    ir, jr = ilo:ihi, jlo:jhi
    fields = (view(state.h, ir, jr), view(state.ζ, ir, jr),
        view(state.Vx, ilo:ihi+1, jr), view(state.Vy, ir, jlo:jhi+1),
        view(state.qx, ilo:ihi+1, jr), view(state.qy, ir, jlo:jhi+1))
    finite = all(A -> all(isfinite, A), fields)
    transverse = maximum(abs, fields[4])
    if OPTIONS.mpi
        finite = MPI.Allreduce(finite, MPI.LAND, grid.comm)
        transverse = MPI.Allreduce(transverse, MPI.MAX, grid.comm)
    end
    hmin = SERIAL ? minimum(state.h) : Solver.minimum_depth(state, grid)
    volume = SERIAL ? sum(state.h) * grid.dx * grid.dy : Solver.volume(state, grid)
    drift = abs(volume / initial_volume - 1)
    finite && hmin > 0 && isfinite(drift) && drift <= 1e-10 && transverse <= 1e-12 ||
        error("Invalid state: finite=$finite min(h)=$hmin volume drift=$drift max|Vy|=$transverse")
    return (; hmin, drift, transverse)
end

# Interpolate the unique descending half-height crossing on the downstream side.
# This is a front-location diagnostic, not an exact discontinuity detector.
function bore_position(x, h, threshold)
    crossings = [i for i in 1:length(x)-1 if x[i+1] >= 0 && h[i] >= threshold > h[i+1]]
    length(crossings) == 1 || return (; x=NaN, crossings=length(crossings))
    i = only(crossings)
    front = x[i] + (h[i] - threshold) / (h[i] - h[i+1]) * (x[i+1] - x[i])
    return (; x=front, crossings=1)
end

observed_order(previous, error, dx) = isnothing(previous) ? NaN :
    error > 0 && previous.error > 0 ? log(previous.error / error) / log(previous.dx / dx) : NaN

function run_resolution(p)
    state, grid = SERIAL ? Solver.initialize_state(p) :
        Solver.initialize_state(p; use_mpi=OPTIONS.mpi, hide_communication=OPTIONS.hide)
    try
        StokerValidation.initialize_planar_dam_break!(state, grid, p)
        !SERIAL && Solver.initialize_halos!(state, grid)
        v0 = SERIAL ? sum(state.h) * grid.dx * grid.dy : Solver.volume(state, grid)
        d = diagnostics(state, grid, v0)
        min_depth, max_drift, max_transverse = d.hmin, d.drift, d.transverse
        t, steps = 0.0, 0
        while t < p.ttot
            dt = Solver.compute_timestep(state, p, grid, t)
            isfinite(dt) && 0 < dt <= p.ttot-t && t+dt > t || error("Invalid timestep $dt at t=$t")
            Solver.step!(state, p, grid, dt)
            t += dt
            steps += 1
            d = diagnostics(state, grid, v0)
            min_depth = min(min_depth, d.hmin)
            max_drift = max(max_drift, d.drift)
            max_transverse = max(max_transverse, d.transverse)
        end
        isapprox(t, p.ttot; rtol=8eps(Float64), atol=0.0) || error("Final time mismatch")
        result = SERIAL ? state : Solver.gather_state(state, p, grid)
        return (; result, t, steps, min_depth, max_drift, max_transverse)
    finally
        !SERIAL && Solver.finalize_grid(grid; finalize_mpi=false)
    end
end

function main()
    rank = OPTIONS.mpi ? MPI.Comm_rank(MPI.COMM_WORLD) : 0
    ranks = OPTIONS.mpi ? MPI.Comm_size(MPI.COMM_WORLD) : 1
    OPTIONS.hide && ranks == 1 && error("Hiding requires multiple ranks")
    stamp = get(ENV, "SLURM_JOB_ID", Dates.format(Dates.now(Dates.UTC), "yyyymmdd-HHMMSS"))
    out = isnothing(OPTIONS.output) ? joinpath(@__DIR__, "results", "stoker-$(OPTIONS.solver)-$(OPTIONS.backend)-$stamp") : abspath(OPTIONS.output)
    # Validate all requested grids and the wall-arrival limit before allocating.
    params = [merge(default_parameters(; ttot=OPTIONS.time),
        (; nx, ny=something(OPTIONS.ny, nx), Bs=0.0, cfl=OPTIONS.cfl)) for nx in OPTIONS.nx]
    p0 = first(params)
    hm = StokerValidation.solve_middle_depth(p0)
    um = 2 * (sqrt(p0.g * p0.ζi) - sqrt(p0.g * hm))
    speed = hm * um / (hm - p0.ζo)
    wall_time = min(p0.lx / (2sqrt(p0.g * p0.ζi)), p0.lx / (2speed))
    OPTIONS.time < wall_time || error("Final time must be < wall arrival t=$wall_time")
    for p in params
        if OPTIONS.mpi && OPTIONS.solver == "base"
            p.ny % ranks == 0 && p.ny ÷ ranks >= 2 || error("Base needs ny divisible by ranks and >=2 owned rows/rank")
        elseif OPTIONS.mpi
            px, py = MPI.Dims_create(ranks, (0, 0))
            p.nx ÷ px >= 3 && p.ny ÷ py >= 3 || error("Too many ranks for $(p.nx)x$(p.ny)")
        end
    end
    if rank == 0
        ispath(out) && error("Output already exists: $out; choose a new --output-dir")
        mkpath(dirname(out))
        mkdir(out)
        write(joinpath(out, "RUNNING"), "Incomplete until COMPLETE is written.\n")
        write_metadata(out, ranks)
        # A dense exact curve, sampled with the same existing analytical routine.
        pd = merge(p0, (; nx=max(4096, 4maximum(OPTIONS.nx)), ny=3))
        dense, gd = REFERENCE.initialize_state(pd)
        StokerValidation.fill_stoker_reference!(dense, gd, pd, hm, OPTIONS.time)
        write_csv(joinpath(out, "exact_depth.csv"), [(; x=gd.xc[i], exact=dense.h[i, 1]) for i in 1:pd.nx])
        xf = range(-pd.lx/2, pd.lx/2; length=pd.nx+1)
        write_csv(joinpath(out, "exact_velocity.csv"), [(; x=xf[i], exact=dense.Vx[i, 1]) for i in 1:pd.nx+1])
        println("Stoker: hm=$hm um=$um shock speed=$speed; wall arrival=$wall_time; output=$out")
    end
    OPTIONS.mpi && MPI.Barrier(MPI.COMM_WORLD)
    rows = NamedTuple[]
    prev_h, prev_u = nothing, nothing
    for p in params
        run = run_resolution(p)
        if rank == 0
            reference, rg = REFERENCE.initialize_state(p)
            StokerValidation.fill_stoker_reference!(reference, rg, p, hm, run.t)
            errors = StokerValidation.stoker_errors(run.result, reference, rg.dx)
            h = vec(sum(run.result.h; dims=2)) ./ p.ny
            u = vec(sum(run.result.Vx; dims=2)) ./ p.ny
            spread_h = maximum(abs, run.result.h .- reshape(h, :, 1))
            spread_u = maximum(abs, run.result.Vx .- reshape(u, :, 1))
            spread_h <= 1e-12 && spread_u <= 1e-12 || error("Planar symmetry lost")
            bore = bore_position(rg.xc, h, (hm+p.ζo)/2)
            exact_front = speed * run.t
            row = (; solver=OPTIONS.solver, backend=OPTIONS.backend, ranks, threads=Threads.nthreads(),
                use_mpi=OPTIONS.mpi, hide_communication=OPTIONS.hide,
                nx=p.nx, ny=p.ny, dx=rg.dx, dy=rg.dy, cfl=p.cfl, final_time=run.t, steps=run.steps,
                g=p.g, lx=p.lx, ly=p.ly, h_left=p.ζi, h_right=p.ζo,
                h_middle=hm, u_middle=um, shock_speed=speed, wall_arrival_time=wall_time,
                errors..., order_l1_h=observed_order(prev_h, errors.l1_h, rg.dx),
                order_l1_u=observed_order(prev_u, errors.l1_u, rg.dx),
                bore_x=bore.x, bore_exact_x=exact_front, bore_crossings=bore.crossings,
                bore_signed_error=bore.x-exact_front, bore_abs_error=abs(bore.x-exact_front),
                min_depth=run.min_depth, max_volume_relative_error=run.max_drift,
                max_abs_vy=run.max_transverse, transverse_spread_h=spread_h, transverse_spread_u=spread_u)
            push!(rows, row)
            prev_h, prev_u = (; error=errors.l1_h, dx=rg.dx), (; error=errors.l1_u, dx=rg.dx)
            suffix = "nx$(p.nx)_ny$(p.ny).csv"
            write_csv(joinpath(out, "depth_$suffix"), [(; x=rg.xc[i], numerical=h[i], exact=reference.h[i, 1]) for i in 1:p.nx])
            xf = range(-p.lx/2, p.lx/2; length=p.nx+1)
            write_csv(joinpath(out, "velocity_$suffix"), [(; x=xf[i], numerical=u[i], exact=reference.Vx[i, 1]) for i in 1:p.nx+1])
            write_csv(joinpath(out, "summary.csv"), rows)
            @printf("%dx%d t=%.3f steps=%d L1rel_h=%.6g L1rel_u=%.6g p_h=%.3f p_u=%.3f bore_error=%.4g\n",
                p.nx, p.ny, run.t, run.steps, errors.relative_l1_h, errors.relative_l1_u,
                row.order_l1_h, row.order_l1_u, row.bore_abs_error)
        end
        OPTIONS.mpi && MPI.Barrier(MPI.COMM_WORLD)
        GC.gc()
    end
    if rank == 0
        rm(joinpath(out, "RUNNING"))
        write(joinpath(out, "COMPLETE"), "Finished UTC: $(Dates.now(Dates.UTC))\n")
        println("Complete. Plot separately: python3 numerical_validation/plot.py $out")
    end
end

try
    main()
catch err
    # A root-only I/O/reference failure must not strand other ranks in a barrier.
    if OPTIONS.mpi && MPI.Initialized() && !MPI.Finalized() && MPI.Comm_size(MPI.COMM_WORLD) > 1
        showerror(stderr, err, catch_backtrace())
        println(stderr)
        MPI.Abort(MPI.COMM_WORLD, 1)
    end
    rethrow()
finally
    OWNS_MPI && !MPI.Finalized() && MPI.Finalize()
end
