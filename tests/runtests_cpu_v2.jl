# CPU-only v2: direct MPI Cartesian topology and staggered halo exchanges.
# Reuse the physical checks against the serial solver, including poisoned
# halos/corners, shared faces, uneven blocks, CFL, conservation and Stoker.
#
# julia --project -t 4 tests/runtests_cpu_v2.jl --cpu --no-mpi
# julia --project -t 2 tests/runtests_cpu_v2.jl --cpu --mpi --ranks 4
# julia --project -t 2 tests/runtests_cpu_v2.jl --cpu --mpi --ranks 4 --hide-communication

include(joinpath(@__DIR__, "support", "cli.jl"))
options = TestCLI.configure(ARGS, @__FILE__)
options.gpu && error("CPU_v2 supports --cpu only")
include(joinpath(@__DIR__, "..", "src", "ShallowWater2D_CPU_v2.jl"))
using .ShallowWater2D_CPU_MPI
# The shared suite uses this name for its selected solver module.
const ShallowWater2D_xPU_MPI = ShallowWater2D_CPU_MPI
include(joinpath(@__DIR__, "support", "validation.jl"))
run_validation(; version="CPU_v2 (MPI.jl)", two_dimensional=true,
                 compare_workspace=false, options)
