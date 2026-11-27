# Test src/ShallowWater2D_xPU_MPI_v2.jl (Cartesian MPI 2D blocks).
# Reuses v1's regression grids, CLI flags and shared physical checks:
# lake at rest, dam breaks, signed velocities, CFL, volume, walls, halos,
# gathering, serial equivalence and analytical Stoker (quick or --stoker-full).
#
# V2 removes hx/hy and computes cross-term snapshots only where consumed.
# Compare every physical field, including valid halos and shared faces, but
# do not compare private workspace arrays against the serial implementation.
#
# Examples from the repository root (threads are per MPI rank):
#   julia --project -t 4 tests/runtests_v2.jl --cpu --no-mpi
#   julia --project -t 4 tests/runtests_v2.jl --cpu --mpi --ranks 4
#   julia --project -t 4 tests/runtests_v2.jl --cpu --mpi --ranks 4 --hide-communication
#   julia --project -t 4 tests/runtests_v2.jl --cpu --no-mpi --stoker-full
# No videos or performance measurements are produced.

include(joinpath(@__DIR__, "support", "cli.jl"))
options = TestCLI.configure(ARGS, @__FILE__)
include(joinpath(@__DIR__, "..", "src", "ShallowWater2D_xPU_MPI_v2.jl"))
using .ShallowWater2D_xPU_MPI
include(joinpath(@__DIR__, "support", "validation.jl"))
run_validation(; version="v2", two_dimensional=true, compare_workspace=false, options)
