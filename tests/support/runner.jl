# Thin versioned entry points set DEFAULT_TEST_SOLVER; all flags/checks live here.
include(joinpath(@__DIR__, "cli.jl"))
options = TestCLI.configure(ARGS, abspath(PROGRAM_FILE); default_solver=DEFAULT_TEST_SOLVER)
const TEST_ROOT = normpath(joinpath(@__DIR__, "..", ".."))

if options.solver == "serial"
    include(joinpath(@__DIR__, "serial_validation.jl"))
else
    solver_file = Dict("base" => "ShallowWater2D_xPU_MPI.jl",
                       "v1" => "ShallowWater2D_xPU_MPI_v1.jl",
                       "v2" => "ShallowWater2D_xPU_MPI_v2.jl",
                       "cpu_v2" => "ShallowWater2D_CPU_v2.jl",
                       "gpu_v2" => "ShallowWater2D_GPU_v2.jl")[options.solver]
    solver_path = joinpath(TEST_ROOT, "src", solver_file)
    gpu_owns_mpi = false
    if options.gpu
        include(joinpath(TEST_ROOT, "scripts", "gpu_device.jl"))
        gpu_owns_mpi = GPUDeviceSelection.select_device!(options.mpi)
    end
    if options.solver == "gpu_v2" && !options.gpu
        # Explicit development aid; never counted as CUDA validation.
        replacements = (
            "using CUDA" => "# CUDA omitted for test-only CPU backend",
            "@init_parallel_stencil(CUDA, Float64, 2, inbounds=true)" =>
                "@init_parallel_stencil(Threads, Float64, 2, inbounds=true)",
            "CUDA.allowscalar(false)" => "nothing",
            "CUDA.synchronize()" => "nothing",
        )
        let source = read(solver_path, String)
            for (original, replacement) in replacements
                count(original, source) == 1 || error("Update test-only substitution for $original")
                source = replace(source, original => replacement)
            end
            println("GPU_v2: CPU kernel check only; CUDA and GPU MPI are not being tested")
            include_string(Main, source, solver_path)
        end
    else
        include(solver_path)
    end
    if options.solver == "cpu_v2"
        const ShallowWater2D_xPU_MPI = ShallowWater2D_CPU_MPI
    elseif options.solver == "gpu_v2"
        const ShallowWater2D_xPU_MPI = ShallowWater2D_GPU_MPI
    end
    using .ShallowWater2D_xPU_MPI
    include(joinpath(@__DIR__, "validation.jl"))
    try
        version = options.solver * (options.gpu ? " (CUDA)" : " (CPU)")
        run_validation(; version, two_dimensional=options.solver != "base", options,
                         compare_workspace=!(options.solver in ("v2", "cpu_v2")))
    finally
        gpu_owns_mpi && !MPI.Finalized() && MPI.Finalize()
    end
end
