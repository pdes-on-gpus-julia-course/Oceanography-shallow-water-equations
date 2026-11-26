# Test for src/ShallowWater2D_xPU_MPI_v1.jl (Cartesian MPI 2D blocks).

# Runs the same physical and serial-equivalence checks as runtests.jl.
# With --hide-communication, both runners check boundary-first flux readiness
# using the real ParallelStencil splitter and the selected CPU/GPU backend.

# Default regression grids for a Px x Py process grid: (8Px,10Py),
# (8Px+1,10Py+1), and (4Px,4Py): divisible, remainder and small-block cases.

# Regression runs up to 50 steps or t=8; --nx/--ny/--steps customize these cases only.
# Stoker defaults to nx=128, t=2. Add --stoker-full for nx=255, t=8 and exact-norm
# relative L1 checks; --verbose prints Stoker diagnostics during either preset.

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
run_validation(; version="v1", two_dimensional=true, options)
