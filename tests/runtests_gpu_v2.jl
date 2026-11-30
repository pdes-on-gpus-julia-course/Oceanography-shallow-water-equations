# GPU_v2 asynchronous steps. GPU execution is the default; MPI requires CUDA-aware MPI
# and one GPU assigned to each rank before fields are allocated.
#
# julia --project tests/runtests_gpu_v2.jl --no-mpi
# julia --project tests/runtests_gpu_v2.jl --mpi --ranks 4
#
# --cpu is a test-only substitution of the ParallelStencil backend and the
# synchronization function. It runs the same kernels and MPI packing logic
# against the serial reference, but does not validate CUDA execution or GPU MPI.
# julia --project -t 2 tests/runtests_gpu_v2.jl --cpu --mpi --ranks 4

include(joinpath(@__DIR__, "support", "cli.jl"))
options = TestCLI.configure(["--gpu"; ARGS], @__FILE__)
options.hide && error("GPU_v2 uses synchronous MPI exchanges; use --no-hide-communication")
solver_path = joinpath(@__DIR__, "..", "src", "ShallowWater2D_GPU_v2.jl")
if options.gpu
    using CUDA
    CUDA.functional() || error("GPU_v2 requires a functional CUDA device; --cpu only checks the numerical kernels on CPU")
    include(solver_path)
else
    replacements = (
        "using CUDA" => "# CUDA import omitted for the test-only CPU backend",
        "@init_parallel_stencil(CUDA, Float64, 2, inbounds=true)" =>
            "@init_parallel_stencil(Threads, Float64, 2, inbounds=true)",
        "CUDA.allowscalar(false)" => "nothing",
        "CUDA.synchronize()" => "nothing",
    )
    let source = read(solver_path, String)
        for (original, replacement) in replacements
            count(original, source) == 1 || error("Update the test-only backend substitution for $original")
            source = replace(source, original => replacement)
        end
        println("GPU_v2: CPU backend substitution; CUDA execution is not being tested")
        include_string(Main, source, solver_path)
    end
end
using .ShallowWater2D_GPU_MPI
const ShallowWater2D_xPU_MPI = ShallowWater2D_GPU_MPI
include(joinpath(@__DIR__, "support", "validation.jl"))
run_validation(; version=options.gpu ? "GPU_v2 (CUDA)" : "GPU_v2 (CPU kernel check)",
                 two_dimensional=true, options)
