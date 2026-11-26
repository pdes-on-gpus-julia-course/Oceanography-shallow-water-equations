# Test src/ShallowWater2D_xPU_MPI.jl (MPI y-slabs).
# Runs the shared numerical checks:
# lake at rest, dam breaks, signed velocities, volume conservation, walls, halos,
# gathering, equivalence with the actual naive solver, and analytical Stoker.
# --hide-communication also checks flux send values using the real splitter.

# Default regression grid: 31 x (12 * ranks), up to 50 steps or t=8.
# Stoker defaults to nx=128, t=2; --stoker-full selects nx=255, t=8 and exact-norm L1 checks.
# --nx/--ny/--steps affect regression only; --verbose prints Stoker diagnostics.

# Examples (run from the repository root):
#   julia --project -t 4 tests/runtests.jl --cpu --no-mpi
#   julia --project -t 1 tests/runtests.jl --cpu --mpi --ranks 4 --hide-communication
# No videos are generated.

# By default we have the following parameters:
#   - CPU Backend
#   - No MPI, only 1 process
#   - No communication hiding
#   - Number of threads are chosen by Julia
#   - if MPI activared, by defulat use 4 processes
#   - If communication hiding is activated,  border widht by defult is (8,2)
#   - Global grid dimension wo MPi is 31 x 12, with MPI default is 31 x 48

include(joinpath(@__DIR__, "support", "cli.jl"))
options = TestCLI.configure(ARGS, @__FILE__)
include(joinpath(@__DIR__, "..", "src", "ShallowWater2D_xPU_MPI.jl"))
using .ShallowWater2D_xPU_MPI
include(joinpath(@__DIR__, "support", "validation.jl"))
run_validation(; version="base", two_dimensional=false, options)
