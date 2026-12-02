# xPU_v1 Cartesian MPI; --cpu/--gpu, uneven grids and optional hiding.
# Shared flags: --solver NAME, --mpi/--no-mpi, --stoker-full, --nx/--ny/--steps.
# Use --help for all options. One solver/backend per Julia process.
const DEFAULT_TEST_SOLVER = "v1"
include(joinpath(@__DIR__, "support", "runner.jl"))
