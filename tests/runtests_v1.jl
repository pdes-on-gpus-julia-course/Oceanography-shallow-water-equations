# Test for src/ShallowWater2D_xPU_MPI_v1.jl (Cartesian MPI 2D blocks).

# Runs the same physical and serial-equivalence checks as runtests.jl, plus a
# scalar check that the flux values to send are ready after boundary computation.

# Default regression grids for a Px x Py process grid: (8Px,10Py),
# (8Px+1,10Py+1), and (4Px,4Py): divisible, remainder and small-block cases.

# Regression runs up to 50 steps or t=8. Stoker runs separately to t=2 with
# 128 columns; --nx/--ny/--steps customize regression cases only.

# Examples (run from the repository root):
#   julia --project -t 4 tests/runtests_v1.jl --cpu --no-mpi
#   julia --project -t 1 tests/runtests_v1.jl --cpu --mpi --ranks 4 --hide-communication

# By default we have the following parameters:
#   - CPU Backend
#   - No MPI, only 1 process
#   - No communication hiding
#   - Number of threads are chosen by Julia
#   - if MPI activared, by defulat use 4 processes
#   - If communication hiding is activated,  border widht by defult is (2,2)
#   - Global grid dimension wo MPi is 8x10 9x11 4x4 , with MPI defulat is 16x20 17x21 8x8

include(joinpath(@__DIR__, "support", "cli.jl"))
options = TestCLI.configure(ARGS, @__FILE__)
include(joinpath(@__DIR__, "..", "src", "ShallowWater2D_xPU_MPI_v1.jl"))
using .ShallowWater2D_xPU_MPI
include(joinpath(@__DIR__, "support", "validation.jl"))
include(joinpath(@__DIR__, "support", "boundary_partition_v1.jl"))
run_validation(; version="v1", two_dimensional=true, options)
